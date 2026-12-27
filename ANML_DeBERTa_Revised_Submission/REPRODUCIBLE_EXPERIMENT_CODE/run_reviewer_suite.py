"""Master prioritized runner for A100 40GB / H200 / Colab GPU execution.

Executes experiments in scientifically prioritized waves:
  Wave 1 (Core Single-Seed Reviewer Controls & Ablations, seed=42):
    E0 (skipped if done), E1, E2, E3, E4, E4-FL, E4_CW_only, E4_LS_only
  Wave 2 (Layer-Selection Sensitivity, seed=42):
    E4 with layers (6, 9, 12), (4, 6, 12), (9, 11, 12)
  Wave 3 (Multi-Seed Matched Waves across seeds 123, 2024, 2025, 3407):
    For each seed: E0, E3, E4-FL, E4 (ensures matched pairs at every checkpoint)

After every wave, recomputes all metrics from saved test_predictions.csv and
updates MULTI_SEED_RESULTS.xlsx and PUBLICATION_QUALITY_FIGURES/.
"""

from __future__ import annotations

import argparse
import json
import os
import sys

import torch

from analyze_multi_seed import build_multi_seed_excel, load_runs
from generate_figures import (
    make_figure1_architecture,
    make_figure2_workflow,
    make_multiseed_and_roc_figures,
    make_seed42_verified_figures,
)
from train_eval import benchmark_h200_throughput, inspect_existing_runs, run_single_experiment


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--project_dir", required=True)
    parser.add_argument("--use_bf16", action="store_true")
    parser.add_argument("--auto_bf16", action="store_true", help="Enable BF16 automatically on SM>=8.0 (A100/L4/H100/H200)")
    parser.add_argument("--skip_bench", action="store_true")
    args = parser.parse_args()

    assert torch.cuda.is_available(), "CUDA GPU is required!"
    sm_major, sm_minor = torch.cuda.get_device_capability(0)
    use_bf16 = bool(args.use_bf16 or (args.auto_bf16 and sm_major >= 8))
    print(f"GPU: {torch.cuda.get_device_name(0)} (SM {sm_major}.{sm_minor}) | use_bf16={use_bf16}", flush=True)

    sub_dir = os.path.join(args.project_dir, "ANML_DeBERTa_Revised_Submission")
    csv_path = os.path.join(args.project_dir, "drug_reviews_with_sentiment.csv")
    results_dir = os.path.join(sub_dir, "COLAB_MULTI_SEED_OUTPUTS")
    sens_dir = os.path.join(sub_dir, "COLAB_LAYER_SENSITIVITY_OUTPUTS")
    fig_dir = os.path.join(sub_dir, "PUBLICATION_QUALITY_FIGURES")
    out_xlsx = os.path.join(sub_dir, "MULTI_SEED_RESULTS.xlsx")
    os.makedirs(results_dir, exist_ok=True)
    os.makedirs(sens_dir, exist_ok=True)

    if not args.skip_bench:
        b = benchmark_h200_throughput(
            csv_path=csv_path,
            variant="E4",
            batch_size=8,
            max_length=512,
            n_steps=60,
            use_bf16=use_bf16,
        )
        print("LIVE BENCHMARK (E4):", json.dumps(b), flush=True)

    # Wave 1: Core seed=42 ablation & Reviewer 2 separated CW/LS + Reviewer 3 E4-FL
    wave1 = ["E0", "E1", "E2", "E3", "E4", "E4-FL", "E4_CW_only", "E4_LS_only"]
    for v in wave1:
        print(f"\n=== [Wave 1] {v} | seed=42 ===", flush=True)
        res = run_single_experiment(
            csv_path=csv_path,
            variant=v,
            seed=42,
            output_dir=results_dir,
            selected_layers=(8, 10, 12),
            batch_size=8,
            max_length=512,
            use_bf16=use_bf16,
        )
        tm = res["test_metrics"]
        print(
            f"DONE {v}_seed42: Acc={tm['accuracy']:.2f}% | MacroF1={tm['macro_f1']:.2f}% | "
            f"NeuP={tm['per_class']['Neutral']['precision']:.2f}% | NeuR={tm['per_class']['Neutral']['recall']:.2f}% | "
            f"NeuF1={tm['per_class']['Neutral']['f1']:.2f}% | Time={res['train_seconds']/60:.1f}m",
            flush=True,
        )

    # Wave 2: Layer-selection sensitivity (seed=42)
    for layers in [(6, 9, 12), (4, 6, 12), (9, 11, 12)]:
        tag = "_".join(map(str, layers))
        out_sub = os.path.join(sens_dir, f"layers_{tag}")
        print(f"\n=== [Wave 2] Layer Sensitivity E4 layers={layers} | seed=42 ===", flush=True)
        res = run_single_experiment(
            csv_path=csv_path,
            variant="E4",
            seed=42,
            output_dir=out_sub,
            selected_layers=layers,
            batch_size=8,
            max_length=512,
            use_bf16=use_bf16,
        )
        tm = res["test_metrics"]
        print(
            f"DONE layers={layers}: Acc={tm['accuracy']:.2f}% | MacroF1={tm['macro_f1']:.2f}% | "
            f"Weights={res['layer_weights']} | Time={res['train_seconds']/60:.1f}m",
            flush=True,
        )

    # Wave 3: Matched multi-seed runs across [123, 2024, 2025, 3407]
    for seed in [123, 2024, 2025, 3407]:
        for v in ["E0", "E3", "E4-FL", "E4"]:
            print(f"\n=== [Wave 3] {v} | seed={seed} ===", flush=True)
            res = run_single_experiment(
                csv_path=csv_path,
                variant=v,
                seed=seed,
                output_dir=results_dir,
                selected_layers=(8, 10, 12),
                batch_size=8,
                max_length=512,
                use_bf16=use_bf16,
            )
            tm = res["test_metrics"]
            print(
                f"DONE {v}_seed{seed}: Acc={tm['accuracy']:.2f}% | MacroF1={tm['macro_f1']:.2f}% | "
                f"NeuF1={tm['per_class']['Neutral']['f1']:.2f}% | Time={res['train_seconds']/60:.1f}m",
                flush=True,
            )
        # Update Excel after each full matched seed wave
        runs = load_runs(results_dir)
        build_multi_seed_excel(runs, results_dir, out_xlsx)
        make_multiseed_and_roc_figures(results_dir, fig_dir)

    print("\nALL WAVES COMPLETE!", flush=True)


if __name__ == "__main__":
    main()
