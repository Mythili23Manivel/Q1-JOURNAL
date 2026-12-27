"""Statistical aggregation and Excel/Markdown report builder.

Computes Mean +/- SD across the 5 random seeds (42, 123, 2024, 2025, 3407)
for E0, E3, FL, and E4, runs per-seed paired McNemar, paired permutation, and
paired bootstrap tests (matching on uniqueID), and builds MULTI_SEED_RESULTS.xlsx
and EXPERIMENTAL_ANALYSIS.md.
"""

from __future__ import annotations

import argparse
import json
import os
from typing import Dict, List

import numpy as np
import openpyxl
from openpyxl.styles import Alignment, Font, PatternFill
import pandas as pd
from scipy.stats import binomtest, ttest_rel, wilcoxon
from sklearn.metrics import accuracy_score, f1_score

VARIANTS = ["E0", "E3", "E4-FL", "E4"]
SEEDS = [42, 123, 2024, 2025, 3407]
CLASSES = ["Negative", "Neutral", "Positive"]


def recompute_metrics_from_predictions_csv(pred_csv_path: str) -> Dict:
    """Recompute every reported test metric directly from saved test_predictions.csv."""
    from sklearn.metrics import confusion_matrix, precision_recall_fscore_support, roc_auc_score
    pdf = pd.read_csv(pred_csv_path)
    y_true = pdf["y_true"].values
    y_prob = pdf[["prob_neg", "prob_neu", "prob_pos"]].values
    y_pred = np.argmax(y_prob, axis=1)
    assert np.array_equal(y_pred, pdf["y_pred"].values), f"y_pred mismatch in {pred_csv_path}"
    acc = accuracy_score(y_true, y_pred) * 100.0
    m_p, m_r, m_f1, _ = precision_recall_fscore_support(y_true, y_pred, average="macro", zero_division=0)
    w_p, w_r, w_f1, _ = precision_recall_fscore_support(y_true, y_pred, average="weighted", zero_division=0)
    pc_p, pc_r, pc_f1, pc_sup = precision_recall_fscore_support(
        y_true, y_pred, labels=[0, 1, 2], average=None, zero_division=0
    )
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1, 2])
    pc_auc = roc_auc_score(y_true, y_prob, multi_class="ovr", average=None, labels=[0, 1, 2])
    per_class = {}
    for idx, cname in enumerate(CLASSES):
        per_class[cname] = {
            "precision": float(pc_p[idx] * 100.0),
            "recall": float(pc_r[idx] * 100.0),
            "f1": float(pc_f1[idx] * 100.0),
            "auc": float(pc_auc[idx] * 100.0),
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
        "macro_auc": float(np.mean(pc_auc) * 100.0),
        "weighted_auc": float(roc_auc_score(y_true, y_prob, multi_class="ovr", average="weighted") * 100.0),
        "per_class": per_class,
        "confusion_matrix": cm.tolist(),
    }


def paired_tests_on_predictions(
    df_a: pd.DataFrame, df_b: pd.DataFrame, n_boot: int = 10000, n_perm: int = 10000, seed: int = 42
) -> Dict:
    """Run exact McNemar, paired permutation (Macro F1), and paired bootstrap CIs."""
    merged = df_a.merge(df_b, on="uniqueID", suffixes=("_a", "_b"))
    assert len(merged) == len(df_a) == len(df_b), "Test IDs do not match 1-to-1"
    assert np.array_equal(merged["y_true_a"].values, merged["y_true_b"].values), "True labels mismatch"

    y_true = merged["y_true_a"].values
    pa = merged["y_pred_a"].values
    pb = merged["y_pred_b"].values

    ca = (pa == y_true)
    cb = (pb == y_true)
    both_correct = int(np.sum(ca & cb))
    both_wrong = int(np.sum((~ca) & (~cb)))
    b_a_only = int(np.sum(ca & (~cb)))  # A correct, B wrong
    c_b_only = int(np.sum((~ca) & cb))  # A wrong, B correct
    mcnemar_p = float(binomtest(min(b_a_only, c_b_only), b_a_only + c_b_only, 0.5, alternative="two-sided").pvalue)

    rng = np.random.default_rng(seed)
    n = len(y_true)
    acc_diffs, mf1_diffs, wf1_diffs = [], [], []
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        yt = y_true[idx]
        ya = pa[idx]
        yb = pb[idx]
        acc_diffs.append((accuracy_score(yt, yb) - accuracy_score(yt, ya)) * 100.0)
        mf1_diffs.append((f1_score(yt, yb, average="macro") - f1_score(yt, ya, average="macro")) * 100.0)
        wf1_diffs.append((f1_score(yt, yb, average="weighted") - f1_score(yt, ya, average="weighted")) * 100.0)

    obs_mf1_diff = (f1_score(y_true, pb, average="macro") - f1_score(y_true, pa, average="macro")) * 100.0
    perm_exceed = 0
    for _ in range(n_perm):
        swap = rng.random(n) < 0.5
        p1 = np.where(swap, pb, pa)
        p2 = np.where(swap, pa, pb)
        diff = (f1_score(y_true, p2, average="macro") - f1_score(y_true, p1, average="macro")) * 100.0
        if abs(diff) >= abs(obs_mf1_diff):
            perm_exceed += 1
    perm_p = float((perm_exceed + 1) / (n_perm + 1))

    return {
        "n_test": n,
        "both_correct": both_correct,
        "both_wrong": both_wrong,
        "a_correct_b_wrong": b_a_only,
        "a_wrong_b_correct": c_b_only,
        "net_gain": c_b_only - b_a_only,
        "mcnemar_p": mcnemar_p,
        "macro_f1_diff_pp": float(obs_mf1_diff),
        "permutation_p_macro_f1": perm_p,
        "boot_ci95_acc": [float(np.percentile(acc_diffs, 2.5)), float(np.percentile(acc_diffs, 97.5))],
        "boot_ci95_macro_f1": [float(np.percentile(mf1_diffs, 2.5)), float(np.percentile(mf1_diffs, 97.5))],
        "boot_ci95_weighted_f1": [float(np.percentile(wf1_diffs, 2.5)), float(np.percentile(wf1_diffs, 97.5))],
    }


def load_runs(results_dir: str) -> List[Dict]:
    runs = []
    for variant in VARIANTS:
        for seed in SEEDS:
            run_dir = os.path.join(results_dir, f"{variant}_seed{seed}")
            mpath = os.path.join(run_dir, "metrics.json")
            ppath = os.path.join(run_dir, "test_predictions.csv")
            if os.path.exists(mpath) and os.path.exists(ppath):
                with open(mpath, "r", encoding="utf-8") as f:
                    d = json.load(f)
                # Recompute directly from saved predictions and verify consistency
                recomp = recompute_metrics_from_predictions_csv(ppath)
                assert abs(recomp["accuracy"] - d["test_metrics"]["accuracy"]) < 1e-4
                d["test_metrics"] = recomp
                runs.append(d)
    return runs


def style_sheet_header(ws, n_cols: int) -> None:
    fill = PatternFill("solid", fgColor="1F4E78")
    font = Font(bold=True, color="FFFFFF")
    for col in range(1, n_cols + 1):
        cell = ws.cell(row=1, column=col)
        cell.fill = fill
        cell.font = font
        cell.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)


def auto_width(ws) -> None:
    for col in ws.columns:
        max_len = max((len(str(c.value or "")) for c in col), default=10)
        ws.column_dimensions[col[0].column_letter].width = min(max(max_len + 3, 12), 45)


def build_multi_seed_excel(runs: List[Dict], results_dir: str, out_xlsx: str) -> None:
    wb = openpyxl.Workbook()

    # Sheet 1: Per_Run_Results (all 20 target slots)
    ws1 = wb.active
    ws1.title = "Per_Run_Results"
    headers1 = [
        "Variant", "Seed", "Status", "Best Epoch", "Val Macro F1 (%)",
        "Test Accuracy (%)", "Macro Precision (%)", "Macro Recall (%)", "Macro F1 (%)",
        "Weighted Precision (%)", "Weighted Recall (%)", "Weighted F1 (%)",
        "Macro AUC (%)", "Weighted AUC (%)",
        "Neg F1 (%)", "Neu P (%)", "Neu R (%)", "Neu F1 (%)", "Pos F1 (%)",
        "Train Time (s)", "Device", "Layer Weights (8,10,12)",
    ]
    ws1.append(headers1)
    run_map = {(r["variant"], r["seed"]): r for r in runs}

    for v in VARIANTS:
        for s in SEEDS:
            r = run_map.get((v, s))
            if r is None:
                ws1.append([v, s, "PENDING_COLAB_GPU"] + [""] * (len(headers1) - 3))
            else:
                tm = r["test_metrics"]
                pc = tm["per_class"]
                lw = ", ".join(f"{w:.4f}" for w in r["layer_weights"]) if r.get("layer_weights") else "N/A"
                ws1.append([
                    v, s, "COMPLETED", r["best_epoch"], round(r["best_val_macro_f1"], 4),
                    round(tm["accuracy"], 4), round(tm["macro_precision"], 4), round(tm["macro_recall"], 4),
                    round(tm["macro_f1"], 4), round(tm["weighted_precision"], 4), round(tm["weighted_recall"], 4),
                    round(tm["weighted_f1"], 4), round(tm["macro_auc"], 4), round(tm["weighted_auc"], 4),
                    round(pc["Negative"]["f1"], 4), round(pc["Neutral"]["precision"], 4),
                    round(pc["Neutral"]["recall"], 4), round(pc["Neutral"]["f1"], 4),
                    round(pc["Positive"]["f1"], 4), round(r["train_seconds"], 1), r.get("device", ""), lw,
                ])
    style_sheet_header(ws1, len(headers1))
    auto_width(ws1)

    # Sheet 2: Mean_SD_Summary
    ws2 = wb.create_sheet("Mean_SD_Summary")
    headers2 = [
        "Variant", "Completed Seeds", "Accuracy (Mean +/- SD)", "Macro F1 (Mean +/- SD)",
        "Weighted F1 (Mean +/- SD)", "Macro AUC (Mean +/- SD)",
        "Neutral Precision (Mean +/- SD)", "Neutral Recall (Mean +/- SD)", "Neutral F1 (Mean +/- SD)",
        "Train Time s (Mean +/- SD)",
    ]
    ws2.append(headers2)
    for v in VARIANTS:
        v_runs = [run_map[(v, s)] for s in SEEDS if (v, s) in run_map]
        if not v_runs:
            ws2.append([v, "0 / 5", "PENDING"] + ["PENDING"] * (len(headers2) - 3))
            continue
        def fmt(vals):
            arr = np.array(vals, dtype=float)
            sd = float(np.std(arr, ddof=1)) if len(arr) > 1 else 0.0
            return f"{np.mean(arr):.2f} +/- {sd:.2f}"
        ws2.append([
            v,
            f"{len(v_runs)} / 5",
            fmt([x["test_metrics"]["accuracy"] for x in v_runs]),
            fmt([x["test_metrics"]["macro_f1"] for x in v_runs]),
            fmt([x["test_metrics"]["weighted_f1"] for x in v_runs]),
            fmt([x["test_metrics"]["macro_auc"] for x in v_runs]),
            fmt([x["test_metrics"]["per_class"]["Neutral"]["precision"] for x in v_runs]),
            fmt([x["test_metrics"]["per_class"]["Neutral"]["recall"] for x in v_runs]),
            fmt([x["test_metrics"]["per_class"]["Neutral"]["f1"] for x in v_runs]),
            fmt([x["train_seconds"] for x in v_runs]),
        ])
    style_sheet_header(ws2, len(headers2))
    auto_width(ws2)

    # Sheet 3: Paired_Comparisons (E4 vs E0, E3, FL across seeds)
    ws3 = wb.create_sheet("Paired_Comparisons")
    headers3 = [
        "Comparison", "Seed", "McNemar b (Base ok/E4 err)", "McNemar c (Base err/E4 ok)",
        "Net Gain", "Exact McNemar p", "Macro F1 Diff (pp)", "Permutation p (Macro F1)",
        "95% Boot CI Acc", "95% Boot CI Macro F1",
    ]
    ws3.append(headers3)
    for base in ["E0", "E3", "E4-FL"]:
        for s in SEEDS:
            pa = os.path.join(results_dir, f"{base}_seed{s}", "test_predictions.csv")
            pb = os.path.join(results_dir, f"E4_seed{s}", "test_predictions.csv")
            if os.path.exists(pa) and os.path.exists(pb):
                res = paired_tests_on_predictions(pd.read_csv(pa), pd.read_csv(pb), seed=s)
                ws3.append([
                    f"E4 vs {base}", s, res["a_correct_b_wrong"], res["a_wrong_b_correct"],
                    res["net_gain"], f"{res['mcnemar_p']:.3e}", round(res["macro_f1_diff_pp"], 4),
                    f"{res['permutation_p_macro_f1']:.4e}",
                    f"[{res['boot_ci95_acc'][0]:+.2f}, {res['boot_ci95_acc'][1]:+.2f}]",
                    f"[{res['boot_ci95_macro_f1'][0]:+.2f}, {res['boot_ci95_macro_f1'][1]:+.2f}]",
                ])
            else:
                ws3.append([f"E4 vs {base}", s] + ["PENDING"] * (len(headers3) - 2))
    style_sheet_header(ws3, len(headers3))
    auto_width(ws3)

    # Sheet 4: Existing_Seed42_Baseline (Verified from Original Manuscript)
    ws4 = wb.create_sheet("Verified_Seed42_Original")
    headers4 = ["Model / Ablation", "Accuracy (%)", "Weighted F1 (%)", "Macro F1 (%)", "Macro AUC (%)", "Weighted AUC (%)", "Neutral F1 (%)", "Source"]
    ws4.append(headers4)
    orig_rows = [
        ["BERT-base-uncased", 79.91, 79.78, 70.14, 90.08, 92.34, 41.17, "Manuscript Table 7 & Fig 6"],
        ["DistilBERT", 86.24, 85.73, 78.16, 94.30, 95.71, 54.84, "Manuscript Table 7 & Fig 6"],
        ["RoBERTa", 87.44, 87.09, 80.13, 94.85, 96.20, 58.58, "Manuscript Table 7 & Fig 6"],
        ["E0 (DeBERTa-v3-base)", 87.67, 87.58, 81.05, 94.98, 96.26, 60.83, "Manuscript Table 7-8 & Fig 6"],
        ["E1 (+Multi-Layer Fusion)", 87.97, 87.75, 81.30, 95.14, 96.35, "N/A (no CM)", "Manuscript Table 8"],
        ["E2 (+Learned Layer Weighting)", 87.90, 87.68, 81.24, 95.14, 96.33, "N/A (no CM)", "Manuscript Table 8"],
        ["E3 (+CW & Label Smoothing)", 87.77, 87.92, 81.90, 95.16, 96.35, "N/A (no CM)", "Manuscript Table 8"],
        ["E4 (Full ANML-DeBERTa)", 89.66, 89.51, 83.94, 96.14, 97.12, 66.46, "Manuscript Table 7-8, 11 & Fig 6"],
    ]
    for r in orig_rows:
        ws4.append(r)
    style_sheet_header(ws4, len(headers4))
    auto_width(ws4)

    wb.save(out_xlsx)
    print(f"Saved {out_xlsx}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--results_dir", required=True)
    parser.add_argument("--out_xlsx", required=True)
    args = parser.parse_args()
    runs = load_runs(args.results_dir)
    build_multi_seed_excel(runs, args.results_dir, args.out_xlsx)


if __name__ == "__main__":
    main()
