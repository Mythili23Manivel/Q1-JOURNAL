"""Task 1b runner: BERT, DistilBERT, RoBERTa, and E4_plain_CE across 5 seeds.

Runs sequentially with identical split (72:8:20, seed=42), recipe (4 epochs 3+1,
batch=8, max_length=512, BF16, AdamW, wd=0.01, clip=1.0, lr=5e-6, head_lr=1.5e-5 for ANML),
and plain CrossEntropyLoss (weight=None, label_smoothing=0.0).
Orders DistilBERT -> BERT -> RoBERTa -> E4_plain_CE so fastest baselines finish first.
"""

from __future__ import annotations

import argparse
import os
import torch

from train_eval import run_single_experiment

SEEDS = [42, 123, 2024, 2025, 3407]
VARIANTS = ["DistilBERT", "BERT", "RoBERTa", "E4_plain_CE"]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--project_dir", required=True)
    parser.add_argument("--use_bf16", action="store_true")
    parser.add_argument("--auto_bf16", action="store_true")
    args = parser.parse_args()

    assert torch.cuda.is_available(), "CUDA GPU is required!"
    sm_major, sm_minor = torch.cuda.get_device_capability(0)
    use_bf16 = bool(args.use_bf16 or (args.auto_bf16 and sm_major >= 8))
    print(f"GPU: {torch.cuda.get_device_name(0)} (SM {sm_major}.{sm_minor}) | BF16={use_bf16}", flush=True)

    results_dir = os.path.join(args.project_dir, "ANML_DeBERTa_Revised_Submission", "COLAB_MULTI_SEED_OUTPUTS")
    csv_path = os.path.join(args.project_dir, "drug_reviews_with_sentiment.csv")
    os.makedirs(results_dir, exist_ok=True)

    for v in VARIANTS:
        for s in SEEDS:
            print(f"\n=== [Task 1b] {v} | seed={s} ===", flush=True)
            res = run_single_experiment(
                csv_path=csv_path,
                variant=v,
                seed=s,
                output_dir=results_dir,
                selected_layers=(8, 10, 12),
                batch_size=8,
                max_length=512,
                stage1_epochs=3,
                stage2_epochs=1,
                encoder_lr=5e-6,
                head_lr=1.5e-5,
                weight_decay=0.01,
                grad_clip=1.0,
                use_bf16=use_bf16,
                allow_tf32=False,
            )
            tm = res["test_metrics"]
            pc = tm["per_class"]
            print(
                f"DONE {v}_seed{s}: Acc={tm['accuracy']:.2f}% | MacroF1={tm['macro_f1']:.2f}% | "
                f"Neu={pc['Neutral']['precision']:.2f}/{pc['Neutral']['recall']:.2f}/{pc['Neutral']['f1']:.2f} | "
                f"Time={res['train_seconds']/60:.1f}m",
                flush=True,
            )

    print("\nTASK 1b ALL 20 RUNS COMPLETE!", flush=True)


if __name__ == "__main__":
    main()
