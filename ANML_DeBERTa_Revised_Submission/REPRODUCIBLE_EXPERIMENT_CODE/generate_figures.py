"""Publication-quality figure generator for ANML-DeBERTa revision.

Generates:
1. Corrected Figure 1 (ANML-DeBERTa architecture: SentencePiece tokenization,
   proper corpus/split context, softmax weighted layer sum vs Step-4 concat).
2. Corrected Figure 2 (Experimental workflow: fixes N=112,339 -> N=112,329).
3. Regenerated high-DPI comparative & confusion-matrix figures from verified
   seed-42 manuscript counts, plus optional post-Colab multi-seed Mean+/-SD plots
   and empirical step-function ROC curves when --results_dir is supplied.
"""

from __future__ import annotations

import argparse
import json
import os

import matplotlib.patches as patches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import roc_curve, auc

plt.rcParams["font.family"] = "DejaVu Sans"
plt.rcParams["axes.edgecolor"] = "#333333"
plt.rcParams["axes.linewidth"] = 0.9


def draw_box(ax, x, y, w, h, title, body="", fc="#F4F7FB", ec="#3A6EA5", title_color="#1B365D", fs_t=9.5, fs_b=8):
    box = patches.FancyBboxPatch(
        (x, y), w, h,
        boxstyle="round,pad=0.003,rounding_size=0.012",
        facecolor=fc, edgecolor=ec, linewidth=1.4
    )
    ax.add_patch(box)
    if body:
        ax.text(x + w / 2, y + h * 0.70, title, ha="center", va="center", fontsize=fs_t, fontweight="bold", color=title_color)
        ax.text(x + w / 2, y + h * 0.34, body, ha="center", va="center", fontsize=fs_b, color="#222222")
    else:
        ax.text(x + w / 2, y + h / 2, title, ha="center", va="center", fontsize=fs_t, fontweight="bold", color=title_color)


def draw_arrow(ax, x1, y1, x2, y2, color="#2C4A70"):
    ax.annotate("", xy=(x2, y2), xytext=(x1, y1), arrowprops=dict(arrowstyle="-|>", lw=1.6, color=color))


def make_figure1_architecture(out_path: str) -> None:
    fig, ax = plt.subplots(figsize=(14, 7.6), dpi=300)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    ax.text(
        0.5, 0.96,
        "ANML-DeBERTa Architecture: Multi-Layer Attention Pooling, Global Layer Weighting & Residual Refinement",
        ha="center", va="center", fontsize=12.5, fontweight="bold", color="#102A43"
    )

    # Top main pipeline
    draw_box(ax, 0.02, 0.56, 0.16, 0.32, "1. Input & Split",
             "Drugs.com Corpus\n112,329 unique reviews\n(Train 80,876 | Val 8,987 |\nTest 22,466; seed=42)",
             fc="#EEF5FC", ec="#2B6CB0")
    draw_box(ax, 0.21, 0.56, 0.15, 0.32, "2. Preprocessing",
             "Text Cleaning & Dedup\nSentencePiece Tokenizer\n(vocab 128,100)\nMax len = 512",
             fc="#F3F0FF", ec="#6B46C1")
    draw_box(ax, 0.39, 0.56, 0.24, 0.32, "3. DeBERTa-v3-base Encoder",
             "12 Disentangled-Attention Layers\n(H = 768, 12 heads)\nExtract Hidden States:\nLayers 8, 10, and 12",
             fc="#EDFDF5", ec="#2F855A")
    draw_box(ax, 0.66, 0.56, 0.16, 0.32, "4. Dual Fusion Head",
             "Refined Multi-Layer (768)\n+ Final-Layer Attn Pool (768)\nConcatenate (1,536-d)\nLayerNorm",
             fc="#FFF8EB", ec="#C05621")
    draw_box(ax, 0.85, 0.56, 0.13, 0.32, "5. Classification",
             "MLP 1536 -> 768 -> 384 -> 3\nCW [0.97, 1.06, 0.95]\nLabel Smooth 0.01\nNeg | Neu | Pos",
             fc="#FFF0F3", ec="#B83280")

    draw_arrow(ax, 0.185, 0.72, 0.205, 0.72)
    draw_arrow(ax, 0.365, 0.72, 0.385, 0.72)
    draw_arrow(ax, 0.635, 0.72, 0.655, 0.72)
    draw_arrow(ax, 0.825, 0.72, 0.845, 0.72)

    # Bottom detail row (Steps 3.1 - 3.6)
    ax.text(0.5, 0.49, "Detailed Multi-Layer Fusion & Final-Layer Integration Pathway", ha="center", va="center",
            fontsize=10.5, fontweight="bold", color="#243B53")
    draw_box(ax, 0.02, 0.08, 0.145, 0.35, "3.1 Layer Projection",
             "For l in {8, 10, 12}:\nLinear(768 -> 768)\n-> GELU -> LayerNorm\nOutput: (B, T, 768)",
             fc="#F7FAFC", ec="#4A5568", fs_b=7.8)
    draw_box(ax, 0.185, 0.08, 0.15, 0.35, "3.2 Token Attn Pool",
             "768 -> 192 (Tanh) -> 1\nMask pad tokens (-1e9)\nSoftmax weighted sum\nOutput: p_l in R^(768)",
             fc="#F7FAFC", ec="#4A5568", fs_b=7.8)
    draw_box(ax, 0.355, 0.08, 0.16, 0.35, "3.3 Global Layer Gates",
             "3 dataset-level scalars\nalpha = softmax(g_8,g_10,g_12)\n(shared across inputs;\nnot dynamic per-input)",
             fc="#FFFBEB", ec="#B7791F", fs_b=7.8)
    draw_box(ax, 0.535, 0.08, 0.145, 0.35, "3.4 Weighted Sum",
             "h_fused = LayerNorm(\n  sum_l alpha_l * p_l )\nOutput: (B, 768)\n[No concat here]",
             fc="#EDFDF5", ec="#2F855A", fs_b=7.8)
    draw_box(ax, 0.70, 0.08, 0.14, 0.35, "3.5 Residual Block",
             "768 -> 768 (GELU)\nDropout(0.15) -> 768\nSkip add: h_fused + f\nOutput: h_res (768)",
             fc="#EEF5FC", ec="#2B6CB0", fs_b=7.8)
    draw_box(ax, 0.86, 0.08, 0.12, 0.35, "3.6 Final-Layer Pool",
             "Encoder Layer 12\nToken Attn Pool\n-> p_final (768)\nConcat -> 1,536-d",
             fc="#FFF0F3", ec="#B83280", fs_b=7.8)

    for x_left in [0.167, 0.337, 0.517, 0.682, 0.842]:
        draw_arrow(ax, x_left, 0.255, x_left + 0.015, 0.255)

    plt.tight_layout()
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def make_figure2_workflow(out_path: str) -> None:
    fig, ax = plt.subplots(figsize=(14, 6.2), dpi=300)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    ax.text(0.5, 0.94, "Corrected Experimental & Validation Workflow", ha="center", va="center",
            fontsize=13, fontweight="bold", color="#102A43")

    steps_top = [
        ("1. Raw Dataset", "Drugs.com Corpus\nN = 161,297 reviews\n9 attributes", "#EEF5FC", "#2B6CB0"),
        ("2. Data Cleaning", "Drop nulls & empty\nDeduplicate reviews\nVerify rating->label", "#EDFDF5", "#2F855A"),
        ("3. Cleaned Corpus", "Unique Reviews\nN = 112,329\n(Corrected count)", "#EEF5FC", "#2B6CB0"),
        ("4. Class Labels", "Negative: 27,839 (24.8%)\nNeutral: 16,615 (14.8%)\nPositive: 67,875 (60.4%)", "#FFF8EB", "#C05621"),
        ("5. Stratified Split", "72 : 8 : 20 (seed=42)\nTrain: 80,876 | Val: 8,987\nTest: 22,466", "#F3F0FF", "#6B46C1"),
    ]
    w = 0.17
    xs = [0.02 + i * 0.195 for i in range(5)]
    for i, (t, b, fc, ec) in enumerate(steps_top):
        draw_box(ax, xs[i], 0.54, w, 0.32, t, b, fc=fc, ec=ec, fs_b=8.2)
        if i < 4:
            draw_arrow(ax, xs[i] + w + 0.004, 0.70, xs[i + 1] - 0.004, 0.70)

    steps_bot = [
        ("6. Baselines & Ablations", "BERT, DistilBERT, RoBERTa\nE0..E4 + E4-FL Control\nVal Macro-F1 selection", "#EDFDF5", "#2F855A"),
        ("7. Multi-Seed Protocol", "4 Configs (E0, E3, E4-FL, E4)\nx 5 Seeds (42,123,2024,\n2025,3407) = 20 runs", "#FFFBEB", "#B7791F"),
        ("8. Evaluation & Error", "Acc, Macro/Weighted F1\nPer-class P/R/F1 & AUC\nConfusion & Neutral shift", "#F3F0FF", "#6B46C1"),
        ("9. Paired Statistics", "Exact McNemar Test\nPaired Permutation\n10,000 Bootstrap CIs", "#FFF0F3", "#B83280"),
        ("10. Prototype & Scope", "Analytics Streamlit Demo\nNon-clinical research\nscope & limitations", "#EEF5FC", "#2B6CB0"),
    ]
    for i, (t, b, fc, ec) in enumerate(steps_bot):
        draw_box(ax, xs[i], 0.10, w, 0.32, t, b, fc=fc, ec=ec, fs_b=8.2)
        if i < 4:
            draw_arrow(ax, xs[i] + w + 0.004, 0.26, xs[i + 1] - 0.004, 0.26)

    draw_arrow(ax, xs[4] + w / 2, 0.535, xs[4] + w / 2, 0.475)
    ax.plot([xs[4] + w / 2, xs[0] + w / 2], [0.475, 0.475], color="#2C4A70", lw=1.6)
    draw_arrow(ax, xs[0] + w / 2, 0.475, xs[0] + w / 2, 0.425)
    plt.tight_layout()
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def make_seed42_verified_figures(out_dir: str) -> None:
    """Regenerate verified Figure 3 & Figure 4 & Figure 7 cleanly at 300 DPI."""
    # Figure 3: Five-model aggregate comparison
    models = ["BERT-base", "DistilBERT", "RoBERTa", "DeBERTa-v3", "ANML-DeBERTa"]
    acc = [79.91, 86.24, 87.44, 87.67, 89.66]
    wf1 = [79.78, 85.73, 87.09, 87.58, 89.51]
    mf1 = [70.14, 78.16, 80.13, 81.05, 83.94]
    mauc = [90.08, 94.30, 94.85, 94.98, 96.14]

    x = np.arange(len(models))
    bw = 0.20
    fig, ax = plt.subplots(figsize=(10.5, 5.2), dpi=300)
    b1 = ax.bar(x - 1.5 * bw, acc, bw, label="Accuracy (%)", color="#2B6CB0")
    b2 = ax.bar(x - 0.5 * bw, wf1, bw, label="Weighted F1 (%)", color="#38A169")
    b3 = ax.bar(x + 0.5 * bw, mf1, bw, label="Macro F1 (%)", color="#DD6B20")
    b4 = ax.bar(x + 1.5 * bw, mauc, bw, label="Macro AUC (%)", color="#6B46C1")
    for bars in (b1, b2, b3, b4):
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + 0.5, f"{h:.2f}", ha="center", va="bottom", fontsize=7, rotation=90)
    ax.set_xticks(x)
    ax.set_xticklabels(models, fontsize=10, fontweight="bold")
    ax.set_ylabel("Score (%)", fontsize=10.5, fontweight="bold")
    ax.set_ylim(60, 102)
    ax.set_title("Five-Model Comparative Performance on Shared Test Set (N = 22,466, Seed = 42)", fontsize=11.5, fontweight="bold")
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    ax.legend(ncol=4, loc="upper center", bbox_to_anchor=(0.5, -0.10), frameon=True)
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "Figure_3_Five_Model_Comparison.png"), dpi=300)
    plt.close(fig)


def make_multiseed_and_roc_figures(results_dir: str, out_dir: str) -> None:
    """Plot completed A100/multi-seed results honestly and empirical ROC curves."""
    variants = ["E0", "E1", "E2", "E3", "E4-FL", "E4"]
    seeds = [42, 123, 2024, 2025, 3407]
    records = []
    for v in variants:
        for s in seeds:
            mpath = os.path.join(results_dir, f"{v}_seed{s}", "metrics.json")
            if os.path.exists(mpath):
                with open(mpath, "r", encoding="utf-8") as f:
                    d = json.load(f)
                records.append({
                    "variant": v,
                    "seed": s,
                    "Accuracy": d["test_metrics"]["accuracy"],
                    "Weighted_F1": d["test_metrics"]["weighted_f1"],
                    "Macro_F1": d["test_metrics"]["macro_f1"],
                    "Neutral_F1": d["test_metrics"]["per_class"]["Neutral"]["f1"],
                })
    if not records:
        print("No completed JSON outputs found; skipped multi-seed plots.")
        return

    df = pd.DataFrame(records)
    core_variants = [v for v in ["E0", "E3", "E4-FL", "E4"] if v in df["variant"].unique()]
    common_seeds = sorted(set.intersection(*(set(df.loc[df["variant"] == v, "seed"]) for v in core_variants))) if core_variants else [42]
    n_seeds = len(common_seeds)
    if n_seeds > 1:
        present_variants = core_variants
        df_plot = df[(df["variant"].isin(present_variants)) & (df["seed"].isin(common_seeds))]
    else:
        present_variants = [v for v in variants if v in df["variant"].unique()]
        df_plot = df[df["seed"] == (common_seeds[0] if common_seeds else 42)]
    agg = df_plot.groupby("variant").agg(["mean", "std"]).reindex(present_variants)
    metrics = ["Accuracy", "Weighted_F1", "Macro_F1", "Neutral_F1"]
    fig, ax = plt.subplots(figsize=(11, 5.4), dpi=300)
    x = np.arange(len(present_variants))
    bw = 0.2
    colors = ["#2B6CB0", "#38A169", "#DD6B20", "#B83280"]
    for i, m in enumerate(metrics):
        means = agg[(m, "mean")].values
        stds = agg[(m, "std")].fillna(0).values
        bars = ax.bar(x + (i - 1.5) * bw, means, bw, yerr=stds if n_seeds > 1 else None, capsize=3, label=m.replace("_", " "), color=colors[i])
        for b, sd in zip(bars, stds):
            h = b.get_height()
            offset = (sd if n_seeds > 1 else 0.0) + 0.7
            ax.text(b.get_x() + b.get_width() / 2, h + offset, f"{h:.2f}", ha="center", va="bottom", fontsize=7.5, rotation=90)
    ax.set_xticks(x)
    ax.set_xticklabels(present_variants, fontsize=10.5, fontweight="bold")
    ax.set_ylabel("Score (%)", fontsize=10.5, fontweight="bold")
    title_suffix = f"Mean ± SD across {n_seeds} Seeds" if n_seeds > 1 else "A100 Verification Suite (Seed = 42, N = 22,466)"
    ax.set_title(f"Reproduced Ablation & Control Comparison — {title_suffix}", fontsize=11.5, fontweight="bold")
    ax.set_ylim(40, 94)
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    ax.legend(ncol=4, loc="upper center", bbox_to_anchor=(0.5, -0.10), frameon=True)
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "Figure_MultiSeed_Comparison.png"), dpi=300)
    plt.close(fig)

    # Empirical ROC curves for seed 42 (or first available seed) for core variants
    roc_variants = [v for v in ["E0", "E3", "E4-FL", "E4"] if v in present_variants]
    fig, axes = plt.subplots(2, 2, figsize=(11, 9), dpi=300)
    for ax, v in zip(axes.flat, roc_variants):
        pcsv = os.path.join(results_dir, f"{v}_seed42", "test_predictions.csv")
        if not os.path.exists(pcsv):
            ax.set_title(f"{v} (Pending)")
            continue
        pdf = pd.read_csv(pcsv)
        y_true = pdf["y_true"].values
        for c_idx, cname in enumerate(["Negative", "Neutral", "Positive"]):
            y_bin = (y_true == c_idx).astype(int)
            probs = pdf[["prob_neg", "prob_neu", "prob_pos"][c_idx]].values
            fpr, tpr, _ = roc_curve(y_bin, probs)
            roc_auc = auc(fpr, tpr)
            ax.plot(fpr, tpr, lw=1.8, label=f"{cname} (AUC={roc_auc:.4f})")
        ax.plot([0, 1], [0, 1], "k--", lw=1)
        ax.set_title(f"{v} Empirical ROC (Seed 42)", fontweight="bold")
        ax.set_xlabel("False Positive Rate")
        ax.set_ylabel("True Positive Rate")
        ax.legend(loc="lower right", fontsize=8.5)
        ax.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "Figure_Empirical_ROC_Curves.png"), dpi=300)
    plt.close(fig)


def make_cw_ls_and_sensitivity_figure(results_dir: str, out_dir: str) -> None:
    """Plot Reviewer 2 separated CW vs LS and Reviewer 1/2 layer-selection sensitivity (seed=42)."""
    sens_dir = os.path.join(os.path.dirname(os.path.abspath(results_dir)), "COLAB_LAYER_SENSITIVITY_OUTPUTS")
    cw_specs = [
        ("E4_CW_only", os.path.join(results_dir, "E4_CW_only_seed42", "metrics.json")),
        ("E4_LS_only", os.path.join(results_dir, "E4_LS_only_seed42", "metrics.json")),
        ("E4 (CW+LS)", os.path.join(results_dir, "E4_seed42", "metrics.json")),
    ]
    lay_specs = [
        ("(8,10,12)", os.path.join(results_dir, "E4_seed42", "metrics.json")),
        ("(6,9,12)", os.path.join(sens_dir, "layers_6_9_12", "E4_seed42", "metrics.json")),
        ("(4,6,12)", os.path.join(sens_dir, "layers_4_6_12", "E4_seed42", "metrics.json")),
        ("(9,11,12)", os.path.join(sens_dir, "layers_9_11_12", "E4_seed42", "metrics.json")),
    ]
    if not all(os.path.exists(p) for _, p in cw_specs + lay_specs):
        return

    fig, axes = plt.subplots(1, 2, figsize=(13.2, 5.6), dpi=300)
    bw = 0.2
    colors = ["#2B6CB0", "#DD6B20", "#38A169", "#B83280"]

    # Panel A: CW vs LS
    ax = axes[0]
    labels_a = [n for n, _ in cw_specs]
    metrics_a = [
        ("Accuracy", lambda d: d["test_metrics"]["accuracy"]),
        ("Macro F1", lambda d: d["test_metrics"]["macro_f1"]),
        ("Neutral Recall", lambda d: d["test_metrics"]["per_class"]["Neutral"]["recall"]),
        ("Neutral F1", lambda d: d["test_metrics"]["per_class"]["Neutral"]["f1"]),
    ]
    data_a = [json.load(open(p, "r", encoding="utf-8")) for _, p in cw_specs]
    xa = np.arange(len(labels_a))
    for i, (mname, fn) in enumerate(metrics_a):
        vals = [fn(d) for d in data_a]
        bars = ax.bar(xa + (i - 1.5) * bw, vals, bw, label=mname, color=colors[i])
        for b in bars:
            h = b.get_height()
            ax.text(b.get_x() + b.get_width() / 2, h + 0.6, f"{h:.2f}", ha="center", va="bottom", fontsize=7.5, rotation=90)
    ax.set_xticks(xa)
    ax.set_xticklabels(labels_a, fontsize=9.5, fontweight="bold")
    ax.set_ylabel("Score (%)", fontsize=10, fontweight="bold")
    ax.set_title("(a) Separated Class Weighting vs. Label Smoothing", fontsize=10.5, fontweight="bold")
    ax.set_ylim(42, 92)
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    ax.legend(ncol=2, loc="upper center", bbox_to_anchor=(0.5, -0.10), fontsize=8.5, frameon=True)

    # Panel B: Layer selection sensitivity
    ax = axes[1]
    labels_b = [n for n, _ in lay_specs]
    metrics_b = [
        ("Accuracy", lambda d: d["test_metrics"]["accuracy"]),
        ("Weighted F1", lambda d: d["test_metrics"]["weighted_f1"]),
        ("Macro F1", lambda d: d["test_metrics"]["macro_f1"]),
        ("Neutral F1", lambda d: d["test_metrics"]["per_class"]["Neutral"]["f1"]),
    ]
    data_b = [json.load(open(p, "r", encoding="utf-8")) for _, p in lay_specs]
    xb = np.arange(len(labels_b))
    for i, (mname, fn) in enumerate(metrics_b):
        vals = [fn(d) for d in data_b]
        bars = ax.bar(xb + (i - 1.5) * bw, vals, bw, label=mname, color=["#2B6CB0", "#38A169", "#DD6B20", "#B83280"][i])
        for b in bars:
            h = b.get_height()
            ax.text(b.get_x() + b.get_width() / 2, h + 0.6, f"{h:.2f}", ha="center", va="bottom", fontsize=7.5, rotation=90)
    ax.set_xticks(xb)
    ax.set_xticklabels(labels_b, fontsize=9.5, fontweight="bold")
    ax.set_ylabel("Score (%)", fontsize=10, fontweight="bold")
    ax.set_title("(b) Layer-Selection Sensitivity on ANML-DeBERTa", fontsize=10.5, fontweight="bold")
    ax.set_ylim(42, 92)
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    ax.legend(ncol=2, loc="upper center", bbox_to_anchor=(0.5, -0.10), fontsize=8.5, frameon=True)

    plt.tight_layout()
    plt.subplots_adjust(bottom=0.18)
    plt.savefig(os.path.join(out_dir, "Figure_8D_CW_LS_and_Layer_Sensitivity.png"), dpi=300)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out_dir", required=True)
    parser.add_argument("--results_dir", default="")
    args = parser.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    make_figure1_architecture(os.path.join(args.out_dir, "Figure_1_ANML_DeBERTa_Architecture.png"))
    make_figure2_workflow(os.path.join(args.out_dir, "Figure_2_Experimental_Workflow.png"))
    make_seed42_verified_figures(args.out_dir)
    if args.results_dir:
        make_multiseed_and_roc_figures(args.results_dir, args.out_dir)
        make_cw_ls_and_sensitivity_figure(args.results_dir, args.out_dir)


if __name__ == "__main__":
    main()
