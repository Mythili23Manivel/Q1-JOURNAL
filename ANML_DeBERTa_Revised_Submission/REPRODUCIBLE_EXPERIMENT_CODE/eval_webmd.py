"""Chained Drugs.com seed-42 reproducibility check + paired WebMD zero-shot evaluation.

Waits until run_today_suite.py finishes cleanly, checks cumulative <=9.0h GPU budget,
verifies seed-42 E0 and E4 exact reproduction on Drugs.com test_predictions.csv,
then evaluates paired seeds (42, 123, 2024, 2025, 3407) of E0 and E4 on webmd_clean_test.csv.
"""

from __future__ import annotations

import argparse
from datetime import datetime
import json
import os
import sys
import time
import traceback

os.environ["TOKENIZERS_PARALLELISM"] = "false"

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader
from transformers import AutoTokenizer

CODE_DIR = os.path.dirname(os.path.abspath(__file__))
BASE_DIR = os.path.dirname(os.path.dirname(CODE_DIR))
DRUGS_CSV = os.path.join(BASE_DIR, "drug_reviews_with_sentiment.csv")
WEBMD_CLEAN_CSV = os.path.join(BASE_DIR, "webmd_clean_test.csv")
MULTI_DIR = os.path.join(os.path.dirname(CODE_DIR), "COLAB_MULTI_SEED_OUTPUTS")
WEBMD_OUT_DIR = os.path.join(os.path.dirname(CODE_DIR), "COLAB_WEBMD_OUTPUTS")
TODAY_STATUS_PATH = os.path.join(BASE_DIR, "today_status.json")
WEBMD_STATUS_PATH = os.path.join(BASE_DIR, "webmd_status.json")

sys.path.insert(0, CODE_DIR)
from data_utils import (  # noqa: E402
    CLASS_NAMES,
    DrugReviewDataset,
    dynamic_collate_fn,
    load_and_clean_dataset,
    make_stratified_splits,
)
from models import ANMLDeBERTaClassifier  # noqa: E402
from train_eval import compute_all_metrics, evaluate_loader  # noqa: E402

SEEDS = [42, 123, 2024, 2025, 3407]
PAIR_VARIANTS = ("E0", "E4")
MAX_TOTAL_HOURS = 8.90
MAX_TOTAL_SECONDS = MAX_TOTAL_HOURS * 3600.0
DEFAULT_PAIR_SEC = 16 * 60  # conservative 16 min per (E0, E4) seed pair at eval bs=32


def write_status(state: dict) -> None:
    os.makedirs(WEBMD_OUT_DIR, exist_ok=True)
    with open(WEBMD_STATUS_PATH, "w", encoding="utf-8") as f:
        json.dump(state, f, indent=2)


def get_suite_start_epoch() -> float:
    if os.path.exists(TODAY_STATUS_PATH):
        with open(TODAY_STATUS_PATH, "r", encoding="utf-8") as f:
            st = json.load(f)
        started_str = st.get("started_at")
        if started_str:
            return datetime.strptime(started_str, "%Y-%m-%d %H:%M:%S").timestamp()
    return time.time()


def wait_for_training_completion(poll_sec: int = 60) -> dict:
    while True:
        if os.path.exists(TODAY_STATUS_PATH):
            with open(TODAY_STATUS_PATH, "r", encoding="utf-8") as f:
                st = json.load(f)
            if st.get("status") != "RUNNING":
                return st
        time.sleep(poll_sec)


def load_saved_model(variant: str, seed: int, device: torch.device) -> ANMLDeBERTaClassifier:
    ckpt_path = os.path.join(MULTI_DIR, f"{variant}_seed{seed}", "best_model.pt")
    if not os.path.exists(ckpt_path):
        raise FileNotFoundError(f"Missing saved checkpoint: {ckpt_path}")
    model = ANMLDeBERTaClassifier(
        variant=variant,
        model_name="microsoft/deberta-v3-base",
        selected_layers=(8, 10, 12),
    ).to(device)
    state = torch.load(ckpt_path, map_location=device, weights_only=True)
    model.load_state_dict(state, strict=True)
    model.eval()
    return model


def verify_seed42_drugs_repro(tokenizer, device: torch.device) -> dict:
    """Re-run seed-42 E0 and E4 on Drugs.com test set and verify 100% prediction match."""
    df = load_and_clean_dataset(DRUGS_CSV)
    _, _, test_df = make_stratified_splits(df, split_seed=42)
    test_ds = DrugReviewDataset(test_df, tokenizer, max_length=512)
    test_loader = DataLoader(
        test_ds,
        batch_size=16,  # exact eval batch_size from train_eval.py (batch_size * 2)
        shuffle=False,
        num_workers=0,
        pin_memory=(device.type == "cuda"),
        collate_fn=dynamic_collate_fn(test_ds.pad_id),
    )

    repro_report = {}
    for variant in PAIR_VARIANTS:
        run_dir = os.path.join(MULTI_DIR, f"{variant}_seed42")
        saved_df = pd.read_csv(os.path.join(run_dir, "test_predictions.csv"))
        with open(os.path.join(run_dir, "metrics.json"), "r", encoding="utf-8") as f:
            saved_met = json.load(f)["test_metrics"]

        model = load_saved_model(variant, 42, device)
        t0 = time.time()
        ids, y_true, probs = evaluate_loader(model, test_loader, device, use_bf16=True)
        elapsed = time.time() - t0
        preds = np.argmax(probs, axis=1)

        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()

        id_match = bool(np.array_equal(ids, saved_df["uniqueID"].values))
        y_match = bool(np.array_equal(y_true, saved_df["y_true"].values))
        n_pred_diff = int(np.sum(preds != saved_df["y_pred"].values))
        saved_probs = saved_df[["prob_neg", "prob_neu", "prob_pos"]].values
        max_prob_diff = float(np.max(np.abs(probs - saved_probs)))
        new_met = compute_all_metrics(y_true, probs)

        repro_report[variant] = {
            "id_exact_match": id_match,
            "y_true_exact_match": y_match,
            "n_total": int(len(preds)),
            "n_pred_diff": n_pred_diff,
            "max_prob_diff": max_prob_diff,
            "saved_acc": float(saved_met["accuracy"]),
            "rerun_acc": float(new_met["accuracy"]),
            "saved_macro_f1": float(saved_met["macro_f1"]),
            "rerun_macro_f1": float(new_met["macro_f1"]),
            "infer_seconds": round(elapsed, 2),
        }
        print(
            f"[REPRO {variant}_seed42] ids={id_match} y={y_match} pred_diff={n_pred_diff}/{len(preds)} "
            f"max_pdiff={max_prob_diff:.6f} acc={new_met['accuracy']:.4f} vs {saved_met['accuracy']:.4f} "
            f"mf1={new_met['macro_f1']:.4f} vs {saved_met['macro_f1']:.4f}",
            flush=True,
        )
        if not (id_match and y_match and n_pred_diff == 0):
            raise RuntimeError(
                f"Drugs.com seed-42 reproduction FAILED for {variant}: "
                f"id_match={id_match}, y_match={y_match}, n_pred_diff={n_pred_diff}"
            )
    return repro_report


def summarize_completed_pairs() -> dict:
    completed_seeds = []
    for s in SEEDS:
        ok = all(
            os.path.exists(os.path.join(WEBMD_OUT_DIR, f"{v}_seed{s}", "metrics.json"))
            for v in PAIR_VARIANTS
        )
        if ok:
            completed_seeds.append(s)

    summary = {"completed_paired_seeds": completed_seeds, "variants": {}}
    if not completed_seeds:
        return summary

    ddof = 1 if len(completed_seeds) > 1 else 0
    for v in PAIR_VARIANTS:
        accs, mf1s, wf1s = [], [], []
        pc = {c: {"p": [], "r": [], "f1": []} for c in CLASS_NAMES}
        for s in completed_seeds:
            with open(os.path.join(WEBMD_OUT_DIR, f"{v}_seed{s}", "metrics.json"), "r", encoding="utf-8") as f:
                tm = json.load(f)["webmd_metrics"]
            accs.append(tm["accuracy"])
            mf1s.append(tm["macro_f1"])
            wf1s.append(tm["weighted_f1"])
            for c in CLASS_NAMES:
                pc[c]["p"].append(tm["per_class"][c]["precision"])
                pc[c]["r"].append(tm["per_class"][c]["recall"])
                pc[c]["f1"].append(tm["per_class"][c]["f1"])

        summary["variants"][v] = {
            "n_seeds": len(completed_seeds),
            "accuracy_mean": round(float(np.mean(accs)), 4),
            "accuracy_sd": round(float(np.std(accs, ddof=ddof)), 4),
            "macro_f1_mean": round(float(np.mean(mf1s)), 4),
            "macro_f1_sd": round(float(np.std(mf1s, ddof=ddof)), 4),
            "weighted_f1_mean": round(float(np.mean(wf1s)), 4),
            "weighted_f1_sd": round(float(np.std(wf1s, ddof=ddof)), 4),
            "per_class": {
                c: {
                    "precision_mean": round(float(np.mean(pc[c]["p"])), 4),
                    "precision_sd": round(float(np.std(pc[c]["p"], ddof=ddof)), 4),
                    "recall_mean": round(float(np.mean(pc[c]["r"])), 4),
                    "recall_sd": round(float(np.std(pc[c]["r"], ddof=ddof)), 4),
                    "f1_mean": round(float(np.mean(pc[c]["f1"])), 4),
                    "f1_sd": round(float(np.std(pc[c]["f1"], ddof=ddof)), 4),
                }
                for c in CLASS_NAMES
            },
        }
    with open(os.path.join(WEBMD_OUT_DIR, "webmd_summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--no_wait", action="store_true")
    parser.add_argument("--webmd_batch_size", type=int, default=32)
    args = parser.parse_args()

    os.makedirs(WEBMD_OUT_DIR, exist_ok=True)
    status = {
        "status": "WAITING_FOR_TRAINING" if not args.no_wait else "STARTING",
        "updated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "max_total_hours": MAX_TOTAL_HOURS,
        "repro_check": None,
        "completed_pairs": [],
        "pending_pairs": list(SEEDS),
        "error": None,
    }
    write_status(status)

    if not args.no_wait:
        print("[WEBMD] Waiting for run_today_suite.py to finish...", flush=True)
        train_st = wait_for_training_completion(poll_sec=60)
        train_status = train_st.get("status")
        print(f"[WEBMD] Training finished with status={train_status} elapsed={train_st.get('elapsed_hours')}h", flush=True)
        if train_status == "ERROR":
            status.update({
                "status": "SKIPPED_TRAINING_ERROR",
                "updated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
                "training_status": train_st,
                "error": f"Training stopped with error: {train_st.get('error')}",
            })
            write_status(status)
            return
        if train_status not in ("COMPLETED_ALL", "STOPPED_BUDGET"):
            status.update({
                "status": "SKIPPED_TRAINING_UNEXPECTED_STATUS",
                "updated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
                "training_status": train_st,
            })
            write_status(status)
            return
        status["training_status"] = train_st

    suite_start_epoch = get_suite_start_epoch()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False

    try:
        remaining = MAX_TOTAL_SECONDS - (time.time() - suite_start_epoch)
        if remaining < 240.0:
            status.update({
                "status": "STOPPED_BUDGET_BEFORE_REPRO",
                "updated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
                "total_elapsed_hours": round((time.time() - suite_start_epoch) / 3600.0, 4),
            })
            write_status(status)
            print(f"[WEBMD] Insufficient budget before repro check ({remaining:.1f}s remaining).", flush=True)
            return

        status.update({"status": "RUNNING_REPRO_CHECK", "updated_at": time.strftime("%Y-%m-%d %H:%M:%S")})
        write_status(status)

        tokenizer = AutoTokenizer.from_pretrained("microsoft/deberta-v3-base")
        repro = verify_seed42_drugs_repro(tokenizer, device)
        status.update({
            "status": "RUNNING_WEBMD",
            "updated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
            "repro_check": repro,
        })
        write_status(status)

        # Load and tokenize cleaned WebMD dataset ONCE
        if not os.path.exists(WEBMD_CLEAN_CSV):
            raise FileNotFoundError(f"Missing cleaned WebMD CSV: {WEBMD_CLEAN_CSV}")
        wdf = pd.read_csv(WEBMD_CLEAN_CSV)
        wdf_ds = wdf.rename(columns={"webmd_id": "uniqueID", "y_true": "label"})
        wds = DrugReviewDataset(wdf_ds, tokenizer, max_length=512)
        wloader = DataLoader(
            wds,
            batch_size=args.webmd_batch_size,
            shuffle=False,
            num_workers=0,
            pin_memory=(device.type == "cuda"),
            collate_fn=dynamic_collate_fn(wds.pad_id),
        )
        rating_map = dict(zip(wdf["webmd_id"].tolist(), wdf["rating"].tolist()))

        observed_pair_secs = []
        completed_pairs = []
        for idx, seed in enumerate(SEEDS):
            already_pair = all(
                os.path.exists(os.path.join(WEBMD_OUT_DIR, f"{v}_seed{seed}", "metrics.json"))
                for v in PAIR_VARIANTS
            )
            if already_pair:
                completed_pairs.append(seed)
                continue

            elapsed_total = time.time() - suite_start_epoch
            remaining = MAX_TOTAL_SECONDS - elapsed_total
            est_pair = (max(observed_pair_secs) * 1.15 + 60.0) if observed_pair_secs else DEFAULT_PAIR_SEC
            if remaining < est_pair:
                pending = SEEDS[idx:]
                summary = summarize_completed_pairs()
                status.update({
                    "status": "STOPPED_BUDGET",
                    "updated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
                    "total_elapsed_hours": round(elapsed_total / 3600.0, 4),
                    "completed_pairs": completed_pairs,
                    "pending_pairs": pending,
                    "webmd_summary": summary,
                })
                write_status(status)
                print(f"[WEBMD BUDGET_STOP] rem={remaining/60:.1f}m < est={est_pair/60:.1f}m. Pending seeds={pending}", flush=True)
                return

            pair_t0 = time.time()
            for variant in PAIR_VARIANTS:
                rdir = os.path.join(WEBMD_OUT_DIR, f"{variant}_seed{seed}")
                os.makedirs(rdir, exist_ok=True)
                model = load_saved_model(variant, seed, device)
                t0 = time.time()
                ids, y_true, probs = evaluate_loader(model, wloader, device, use_bf16=True)
                infer_sec = time.time() - t0
                del model
                if device.type == "cuda":
                    torch.cuda.empty_cache()

                preds = np.argmax(probs, axis=1)
                pred_df = pd.DataFrame({
                    "webmd_id": ids,
                    "rating": [rating_map[int(i)] for i in ids],
                    "y_true": y_true,
                    "y_pred": preds,
                    "prob_neg": probs[:, 0],
                    "prob_neu": probs[:, 1],
                    "prob_pos": probs[:, 2],
                })
                pred_path = os.path.join(rdir, "webmd_predictions.csv")
                pred_df.to_csv(pred_path, index=False)

                saved = pd.read_csv(pred_path)
                met = compute_all_metrics(
                    saved["y_true"].values,
                    saved[["prob_neg", "prob_neu", "prob_pos"]].values,
                )
                pd.DataFrame(
                    met["confusion_matrix"],
                    index=[f"True_{c}" for c in CLASS_NAMES],
                    columns=[f"Pred_{c}" for c in CLASS_NAMES],
                ).to_csv(os.path.join(rdir, "confusion_matrix.csv"))

                run_res = {
                    "dataset": "WebMD-Drug-Reviews-Dataset (OpenML 43683, CC0)",
                    "n_samples": int(len(saved)),
                    "variant": variant,
                    "seed": seed,
                    "precision": "BF16",
                    "batch_size": args.webmd_batch_size,
                    "infer_seconds": round(infer_sec, 2),
                    "webmd_metrics": met,
                }
                with open(os.path.join(rdir, "metrics.json"), "w", encoding="utf-8") as f:
                    json.dump(run_res, f, indent=2)
                print(
                    f"[WEBMD {variant}_seed{seed}] Acc={met['accuracy']:.2f}% | MF1={met['macro_f1']:.2f}% "
                    f"| NeuP={met['per_class']['Neutral']['precision']:.2f}% | NeuR={met['per_class']['Neutral']['recall']:.2f}% "
                    f"| time={infer_sec/60:.1f}m",
                    flush=True,
                )

            observed_pair_secs.append(time.time() - pair_t0)
            completed_pairs.append(seed)
            summary = summarize_completed_pairs()
            status.update({
                "updated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
                "total_elapsed_hours": round((time.time() - suite_start_epoch) / 3600.0, 4),
                "completed_pairs": completed_pairs,
                "pending_pairs": SEEDS[idx + 1:],
                "webmd_summary": summary,
            })
            write_status(status)

        summary = summarize_completed_pairs()
        status.update({
            "status": "COMPLETED_ALL",
            "updated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
            "total_elapsed_hours": round((time.time() - suite_start_epoch) / 3600.0, 4),
            "completed_pairs": completed_pairs,
            "pending_pairs": [],
            "webmd_summary": summary,
        })
        write_status(status)
        print("[WEBMD] ALL 5 E0/E4 PAIRS COMPLETE!", flush=True)

    except Exception as exc:
        tb = traceback.format_exc()
        print(f"[WEBMD ERROR] {exc}\n{tb}", flush=True)
        status.update({
            "status": "ERROR",
            "updated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
            "total_elapsed_hours": round((time.time() - suite_start_epoch) / 3600.0, 4),
            "error": str(exc),
            "traceback": tb,
        })
        write_status(status)
        sys.exit(1)


if __name__ == "__main__":
    main()
