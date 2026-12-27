"""Reproducible multi-seed training and evaluation runner.

Implements the two-stage 4-epoch protocol (3 epochs + 1 continued epoch
from the epoch-3 checkpoint) with validation Macro-F1 checkpoint selection,
pre-tokenized dynamic batch padding (mathematically identical to max_length=512),
optional BF16 mixed precision for H200/Hopper GPUs, per-epoch checkpointing and
mid-run resume, automatic skip of completed metrics.json, and strict train/val/test isolation.
"""

from __future__ import annotations

import argparse
from contextlib import nullcontext
import json
import os
import platform
import random
import time
from typing import Dict, List, Optional, Tuple

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    precision_recall_fscore_support,
    roc_auc_score,
)
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from transformers import AutoTokenizer

from data_utils import (
    CLASS_NAMES,
    DrugReviewDataset,
    dynamic_collate_fn,
    load_and_clean_dataset,
    make_stratified_splits,
    save_split_manifests,
)
from models import (
    ANMLDeBERTaClassifier,
    BASELINE_MODEL_MAP,
    CLS_ONLY_VARIANTS,
    count_parameters,
)

CLASS_WEIGHTS = [0.97, 1.06, 0.95]
LABEL_SMOOTHING = 0.01


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def inspect_existing_runs(
    output_dir: str,
    variants: Optional[List[str]] = None,
    seeds: Optional[List[int]] = None,
) -> List[Dict]:
    """Audit existing metrics.json and latest_checkpoint.pt files before launching."""
    variants = variants or ["E0", "E1", "E2", "E3", "E4-FL", "E4"]
    seeds = seeds or [42, 123, 2024, 2025, 3407]
    rows = []
    for v in variants:
        for s in seeds:
            rdir = os.path.join(output_dir, f"{v}_seed{s}")
            mpath = os.path.join(rdir, "metrics.json")
            lpath = os.path.join(rdir, "latest_checkpoint.pt")
            if os.path.exists(mpath):
                with open(mpath, "r", encoding="utf-8") as f:
                    m = json.load(f)
                tm = m.get("test_metrics", {})
                rows.append({
                    "run": f"{v}_seed{s}",
                    "status": "COMPLETED (SKIP)",
                    "acc": round(tm.get("accuracy", 0.0), 2),
                    "macro_f1": round(tm.get("macro_f1", 0.0), 2),
                    "time_min": round(m.get("train_seconds", 0.0) / 60.0, 1),
                })
            elif os.path.exists(lpath):
                rows.append({"run": f"{v}_seed{s}", "status": "PARTIAL (RESUMABLE)", "acc": None, "macro_f1": None, "time_min": None})
            else:
                rows.append({"run": f"{v}_seed{s}", "status": "NOT_STARTED", "acc": None, "macro_f1": None, "time_min": None})
    return rows


def compute_all_metrics(y_true: np.ndarray, y_prob: np.ndarray) -> Dict:
    y_pred = np.argmax(y_prob, axis=1)
    acc = accuracy_score(y_true, y_pred) * 100.0
    m_p, m_r, m_f1, _ = precision_recall_fscore_support(
        y_true, y_pred, average="macro", zero_division=0
    )
    w_p, w_r, w_f1, _ = precision_recall_fscore_support(
        y_true, y_pred, average="weighted", zero_division=0
    )
    pc_p, pc_r, pc_f1, pc_sup = precision_recall_fscore_support(
        y_true, y_pred, labels=[0, 1, 2], average=None, zero_division=0
    )
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1, 2])
    per_class_auc = roc_auc_score(
        y_true, y_prob, multi_class="ovr", average=None, labels=[0, 1, 2]
    )
    macro_auc = float(np.mean(per_class_auc) * 100.0)
    weighted_auc = float(
        roc_auc_score(y_true, y_prob, multi_class="ovr", average="weighted") * 100.0
    )

    per_class = {}
    for idx, cname in enumerate(CLASS_NAMES):
        per_class[cname] = {
            "precision": float(pc_p[idx] * 100.0),
            "recall": float(pc_r[idx] * 100.0),
            "f1": float(pc_f1[idx] * 100.0),
            "auc": float(per_class_auc[idx] * 100.0),
            "support": int(pc_sup[idx]),
            "errors": int(pc_sup[idx] - cm[idx, idx]),
        }

    return {
        "accuracy": float(acc),
        "macro_precision": float(m_p * 100.0),
        "macro_recall": float(m_r * 100.0),
        "macro_f1": float(m_f1 * 100.0),
        "weighted_precision": float(w_p * 100.0),
        "weighted_recall": float(w_r * 100.0),
        "weighted_f1": float(w_f1 * 100.0),
        "macro_auc": macro_auc,
        "weighted_auc": weighted_auc,
        "per_class": per_class,
        "confusion_matrix": cm.tolist(),
    }


def _autocast_ctx(device: torch.device, use_bf16: bool):
    if use_bf16 and device.type == "cuda":
        return torch.amp.autocast("cuda", dtype=torch.bfloat16)
    return nullcontext()


@torch.no_grad()
def evaluate_loader(
    model: nn.Module, loader: DataLoader, device: torch.device, use_bf16: bool = False
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    model.eval()
    all_ids, all_y, all_probs = [], [], []
    for batch in loader:
        input_ids = batch["input_ids"].to(device, non_blocking=True)
        attention_mask = batch["attention_mask"].to(device, non_blocking=True)
        with _autocast_ctx(device, use_bf16):
            logits = model(input_ids=input_ids, attention_mask=attention_mask)
        probs = torch.softmax(logits.float(), dim=-1).cpu().numpy()
        all_probs.append(probs)
        all_y.append(batch["labels"].numpy())
        all_ids.append(batch["uniqueID"].numpy())
    return (
        np.concatenate(all_ids),
        np.concatenate(all_y),
        np.vstack(all_probs),
    )


def build_criterion(variant: str, device: torch.device) -> nn.Module:
    cw_variants = ("E3", "E3_noncum", "E3_CW_only", "E4-FL", "FL", "E4_CW_only", "E4")
    ls_variants = ("E3", "E3_noncum", "E3_LS_only", "E4-FL", "FL", "E4_LS_only", "E4")
    weight = torch.tensor(CLASS_WEIGHTS, dtype=torch.float32, device=device) if variant in cw_variants else None
    ls = LABEL_SMOOTHING if variant in ls_variants else 0.0
    return nn.CrossEntropyLoss(weight=weight, label_smoothing=ls)


def benchmark_h200_throughput(
    csv_path: str,
    variant: str = "E3",
    model_name: str = "microsoft/deberta-v3-base",
    batch_size: int = 8,
    max_length: int = 512,
    n_steps: int = 100,
    use_bf16: bool = False,
    allow_tf32: bool = False,
) -> Dict:
    """Measure real GPU throughput over n_steps training batches and project 4-epoch runtime."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = allow_tf32
        torch.backends.cudnn.allow_tf32 = allow_tf32

    df = load_and_clean_dataset(csv_path)
    train_df, _, _ = make_stratified_splits(df, split_seed=42)
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    subset = train_df.iloc[: min(len(train_df), batch_size * (n_steps + 20))].copy()
    ds = DrugReviewDataset(subset, tokenizer, max_length=max_length)
    loader = DataLoader(
        ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
        pin_memory=(device.type == "cuda"),
        collate_fn=dynamic_collate_fn(ds.pad_id),
    )
    model = ANMLDeBERTaClassifier(variant=variant, model_name=model_name).to(device)
    criterion = build_criterion(variant, device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=5e-6, weight_decay=0.01)
    model.train()

    warmup = 10
    measured = 0
    t0 = None
    for idx, batch in enumerate(loader):
        optimizer.zero_grad(set_to_none=True)
        input_ids = batch["input_ids"].to(device, non_blocking=True)
        attention_mask = batch["attention_mask"].to(device, non_blocking=True)
        labels = batch["labels"].to(device, non_blocking=True)
        with _autocast_ctx(device, use_bf16):
            logits = model(input_ids=input_ids, attention_mask=attention_mask)
            loss = criterion(logits.float(), labels)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()

        if idx + 1 == warmup:
            if device.type == "cuda":
                torch.cuda.synchronize()
            t0 = time.time()
        elif idx + 1 > warmup:
            measured += 1
            if measured >= n_steps:
                break

    if device.type == "cuda":
        torch.cuda.synchronize()
    elapsed = time.time() - t0
    sec_per_step = elapsed / max(1, measured)
    steps_per_epoch = int(np.ceil(len(train_df) / batch_size))
    est_epoch_min = (steps_per_epoch * sec_per_step) / 60.0
    est_4ep_min = est_epoch_min * 4.0 * 1.06  # +6% for val/test eval & ckpt I/O
    runs_in_180m = int(180.0 // est_4ep_min) if est_4ep_min > 0 else 0
    return {
        "variant": variant,
        "precision": "BF16" if use_bf16 else ("TF32" if allow_tf32 else "FP32"),
        "batch_size": batch_size,
        "steps_per_epoch": steps_per_epoch,
        "sec_per_step": round(sec_per_step, 4),
        "est_epoch_min": round(est_epoch_min, 2),
        "est_4epoch_run_min": round(est_4ep_min, 1),
        "est_runs_per_180m": runs_in_180m,
    }


def run_single_experiment(
    csv_path: str,
    variant: str,
    seed: int,
    output_dir: str,
    model_name: str = "microsoft/deberta-v3-base",
    selected_layers: Tuple[int, ...] = (8, 10, 12),
    split_seed: int = 42,
    batch_size: int = 8,
    max_length: int = 512,
    stage1_epochs: int = 3,
    stage2_epochs: int = 1,
    encoder_lr: float = 5e-6,
    head_lr: float = 1.5e-5,
    weight_decay: float = 0.01,
    grad_clip: float = 1.0,
    use_bf16: bool = False,
    allow_tf32: bool = False,
    log_every_steps: int = 1000,
) -> Dict:
    if variant == "FL":
        variant = "E4-FL"
    if variant in BASELINE_MODEL_MAP and model_name == "microsoft/deberta-v3-base":
        model_name = BASELINE_MODEL_MAP[variant]
    set_seed(seed)
    run_name = f"{variant}_seed{seed}"
    run_dir = os.path.join(output_dir, run_name)
    os.makedirs(run_dir, exist_ok=True)
    summary_path = os.path.join(run_dir, "metrics.json")
    if os.path.exists(summary_path):
        print(f"[SKIP] {run_name} already completed: {summary_path}", flush=True)
        with open(summary_path, "r", encoding="utf-8") as f:
            return json.load(f)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_pin = device.type == "cuda"
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = allow_tf32
        torch.backends.cudnn.allow_tf32 = allow_tf32

    df = load_and_clean_dataset(csv_path)
    train_df, val_df, test_df = make_stratified_splits(df, split_seed=split_seed)
    splits_dir = os.path.join(output_dir, "splits")
    if not os.path.exists(os.path.join(splits_dir, "test_ids.csv")):
        save_split_manifests(train_df, val_df, test_df, splits_dir)

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    train_ds = DrugReviewDataset(train_df, tokenizer, max_length=max_length)
    val_ds = DrugReviewDataset(val_df, tokenizer, max_length=max_length)
    test_ds = DrugReviewDataset(test_df, tokenizer, max_length=max_length)
    collate_fn = dynamic_collate_fn(train_ds.pad_id)

    gen = torch.Generator()
    gen.manual_seed(seed)
    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        generator=gen,
        num_workers=0,
        pin_memory=use_pin,
        collate_fn=collate_fn,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=batch_size * 2,
        shuffle=False,
        num_workers=0,
        pin_memory=use_pin,
        collate_fn=collate_fn,
    )
    test_loader = DataLoader(
        test_ds,
        batch_size=batch_size * 2,
        shuffle=False,
        num_workers=0,
        pin_memory=use_pin,
        collate_fn=collate_fn,
    )

    model = ANMLDeBERTaClassifier(
        variant=variant,
        model_name=model_name,
        selected_layers=selected_layers,
    ).to(device)
    param_info = count_parameters(model)
    criterion = build_criterion(variant, device)

    if variant in CLS_ONLY_VARIANTS:
        optimizer = torch.optim.AdamW(
            model.parameters(), lr=encoder_lr, weight_decay=weight_decay
        )
    else:
        optimizer = torch.optim.AdamW(
            model.parameter_groups(encoder_lr=encoder_lr, head_lr=head_lr, weight_decay=weight_decay)
        )

    precision_tag = "BF16" if use_bf16 else ("TF32" if allow_tf32 else "FP32")
    cw_variants = ("E3", "E3_noncum", "E3_CW_only", "E4-FL", "E4_CW_only", "E4")
    ls_variants = ("E3", "E3_noncum", "E3_LS_only", "E4-FL", "E4_LS_only", "E4")
    import sklearn, transformers
    try:
        import sentencepiece
        sp_ver = sentencepiece.__version__
    except Exception:
        sp_ver = "N/A"
    sw_info = {
        "python": platform.python_version(),
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "transformers": transformers.__version__,
        "sklearn": sklearn.__version__,
        "pandas": pd.__version__,
        "numpy": np.__version__,
        "sentencepiece": sp_ver,
    }
    run_config = {
        "variant": variant,
        "seed": seed,
        "split_seed": split_seed,
        "model_name": model_name,
        "selected_layers": list(model.selected_layers),
        "batch_size": batch_size,
        "max_length": max_length,
        "dynamic_padding": True,
        "stage1_epochs": stage1_epochs,
        "stage2_epochs": stage2_epochs,
        "encoder_lr": encoder_lr,
        "head_lr": encoder_lr if variant in CLS_ONLY_VARIANTS else head_lr,
        "weight_decay": weight_decay,
        "grad_clip": grad_clip,
        "class_weights": CLASS_WEIGHTS if variant in cw_variants else None,
        "label_smoothing": LABEL_SMOOTHING if variant in ls_variants else 0.0,
        "amp_enabled": bool(use_bf16),
        "allow_tf32": bool(allow_tf32),
        "precision": precision_tag,
        "selection_metric": "val_macro_f1",
        "params": param_info,
        "split_sizes": {"train": len(train_df), "val": len(val_df), "test": len(test_df)},
        "software": sw_info,
        "device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
    }
    with open(os.path.join(run_dir, "config.json"), "w", encoding="utf-8") as f:
        json.dump(run_config, f, indent=2)
    run_log_path = os.path.join(run_dir, "train.log")
    def _rlog(msg: str) -> None:
        print(msg, flush=True)
        with open(run_log_path, "a", encoding="utf-8") as lf:
            lf.write(msg + "\n")
    _rlog(f"[START] {run_name} model={model_name} prec={precision_tag} lr={encoder_lr}/{run_config['head_lr']} cw={run_config['class_weights']} ls={run_config['label_smoothing']}")

    best_val_f1 = -1.0
    best_epoch = -1
    start_epoch = 1
    prior_elapsed = 0.0
    history = []

    best_ckpt_path = os.path.join(run_dir, "best_model.pt")
    epoch3_ckpt_path = os.path.join(run_dir, "epoch3_checkpoint.pt")
    latest_ckpt_path = os.path.join(run_dir, "latest_checkpoint.pt")

    if os.path.exists(latest_ckpt_path):
        ckpt = torch.load(latest_ckpt_path, map_location=device, weights_only=False)
        model.load_state_dict(ckpt["model_state_dict"])
        optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        start_epoch = int(ckpt["epoch"]) + 1
        best_val_f1 = float(ckpt["best_val_f1"])
        best_epoch = int(ckpt["best_epoch"])
        prior_elapsed = float(ckpt.get("elapsed_seconds", 0.0))
        history = list(ckpt.get("history", []))
        print(f"[RESUME] {run_name} resuming from epoch {start_epoch}", flush=True)

    t_start = time.time()
    total_epochs = stage1_epochs + stage2_epochs
    for epoch in range(start_epoch, total_epochs + 1):
        if epoch == stage1_epochs + 1 and os.path.exists(epoch3_ckpt_path):
            ckpt = torch.load(epoch3_ckpt_path, map_location=device, weights_only=False)
            model.load_state_dict(ckpt["model_state_dict"])
            optimizer.load_state_dict(ckpt["optimizer_state_dict"])

        model.train()
        running_loss = 0.0
        for step, batch in enumerate(train_loader, start=1):
            optimizer.zero_grad(set_to_none=True)
            input_ids = batch["input_ids"].to(device, non_blocking=True)
            attention_mask = batch["attention_mask"].to(device, non_blocking=True)
            labels = batch["labels"].to(device, non_blocking=True)
            with _autocast_ctx(device, use_bf16):
                logits = model(input_ids=input_ids, attention_mask=attention_mask)
                loss = criterion(logits.float(), labels)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            optimizer.step()
            running_loss += float(loss.item())
            if log_every_steps and step % log_every_steps == 0:
                print(
                    f"[{run_name}] Ep {epoch}/{total_epochs} step {step}/{len(train_loader)} "
                    f"| loss={running_loss/step:.4f}",
                    flush=True,
                )

        _, val_y, val_prob = evaluate_loader(model, val_loader, device, use_bf16=use_bf16)
        val_metrics = compute_all_metrics(val_y, val_prob)
        avg_loss = running_loss / max(1, len(train_loader))
        history.append(
            {
                "epoch": epoch,
                "train_loss": avg_loss,
                "val_accuracy": val_metrics["accuracy"],
                "val_macro_f1": val_metrics["macro_f1"],
                "val_weighted_f1": val_metrics["weighted_f1"],
            }
        )
        _rlog(
            f"[{run_name}] Epoch {epoch}/{total_epochs} | loss={avg_loss:.4f} "
            f"| val_acc={val_metrics['accuracy']:.2f}% | val_macro_f1={val_metrics['macro_f1']:.2f}%"
        )

        if epoch == stage1_epochs:
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "epoch": epoch,
                },
                epoch3_ckpt_path,
            )

        if val_metrics["macro_f1"] > best_val_f1:
            best_val_f1 = val_metrics["macro_f1"]
            best_epoch = epoch
            torch.save(model.state_dict(), best_ckpt_path)

        torch.save(
            {
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "best_val_f1": best_val_f1,
                "best_epoch": best_epoch,
                "elapsed_seconds": prior_elapsed + (time.time() - t_start),
                "history": history,
            },
            latest_ckpt_path,
        )

    train_seconds = prior_elapsed + (time.time() - t_start)

    # Load best validation checkpoint ONLY for final test evaluation
    model.load_state_dict(torch.load(best_ckpt_path, map_location=device, weights_only=True))
    t_inf0 = time.time()
    test_ids, test_y, test_prob = evaluate_loader(model, test_loader, device, use_bf16=use_bf16)
    infer_seconds = time.time() - t_inf0

    preds_df = pd.DataFrame(
        {
            "uniqueID": test_ids,
            "y_true": test_y,
            "y_pred": np.argmax(test_prob, axis=1),
            "prob_neg": test_prob[:, 0],
            "prob_neu": test_prob[:, 1],
            "prob_pos": test_prob[:, 2],
        }
    )
    preds_path = os.path.join(run_dir, "test_predictions.csv")
    preds_df.to_csv(preds_path, index=False)

    # Compute all reported test metrics strictly from saved predictions
    saved_preds = pd.read_csv(preds_path)
    y_true_saved = saved_preds["y_true"].values
    y_prob_saved = saved_preds[["prob_neg", "prob_neu", "prob_pos"]].values
    test_metrics = compute_all_metrics(y_true_saved, y_prob_saved)

    cm_df = pd.DataFrame(
        test_metrics["confusion_matrix"],
        index=[f"True_{c}" for c in CLASS_NAMES],
        columns=[f"Pred_{c}" for c in CLASS_NAMES],
    )
    cm_df.to_csv(os.path.join(run_dir, "confusion_matrix.csv"))

    result = {
        "variant": variant,
        "seed": seed,
        "split_seed": split_seed,
        "selected_layers": list(model.selected_layers),
        "precision": precision_tag,
        "batch_size": batch_size,
        "dynamic_padding": True,
        "best_epoch": best_epoch,
        "best_val_macro_f1": float(best_val_f1),
        "layer_weights": model.get_layer_weights(),
        "params": param_info,
        "train_seconds": float(train_seconds),
        "test_infer_seconds": float(infer_seconds),
        "device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
        "software": sw_info,
        "history": history,
        "test_metrics": test_metrics,
    }
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2)
    _rlog(
        f"[DONE] {run_name} | best_ep={best_epoch} | test_acc={test_metrics['accuracy']:.2f}% "
        f"| test_macro_f1={test_metrics['macro_f1']:.2f}% | time={train_seconds/60:.1f}m"
    )
    for tmp_ckpt in (latest_ckpt_path, epoch3_ckpt_path):
        if os.path.exists(tmp_ckpt):
            os.remove(tmp_ckpt)
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv_path", required=True)
    parser.add_argument("--output_dir", required=True)
    parser.add_argument("--variants", nargs="+", default=["E0", "E3", "E4-FL", "E4"])
    parser.add_argument("--seeds", nargs="+", type=int, default=[42, 123, 2024, 2025, 3407])
    parser.add_argument("--layers", nargs="+", type=int, default=[8, 10, 12])
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--bf16", action="store_true")
    parser.add_argument("--tf32", action="store_true")
    args = parser.parse_args()

    for variant in args.variants:
        for seed in args.seeds:
            run_single_experiment(
                csv_path=args.csv_path,
                variant=variant,
                seed=seed,
                output_dir=args.output_dir,
                selected_layers=tuple(args.layers),
                batch_size=args.batch_size,
                use_bf16=args.bf16,
                allow_tf32=args.tf32,
            )


if __name__ == "__main__":
    main()
