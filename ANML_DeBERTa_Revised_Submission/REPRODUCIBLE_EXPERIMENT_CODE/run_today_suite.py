"""Run Task 3 (PubMedBERT x5) and Task 4 (ScalarMix x5) with <=9 GPU hour guard."""

from __future__ import annotations

import json
import os
import sys
import time
import traceback

os.environ["TOKENIZERS_PARALLELISM"] = "false"

CODE_DIR = os.path.dirname(os.path.abspath(__file__))
BASE_DIR = os.path.dirname(os.path.dirname(CODE_DIR))
CSV_PATH = os.path.join(BASE_DIR, "drug_reviews_with_sentiment.csv")
OUT_DIR = os.path.join(os.path.dirname(CODE_DIR), "COLAB_MULTI_SEED_OUTPUTS")
STATUS_PATH = os.path.join(BASE_DIR, "today_status.json")

sys.path.insert(0, CODE_DIR)
from train_eval import run_single_experiment  # noqa: E402

SEEDS = [42, 123, 2024, 2025, 3407]
VARIANTS = ["PubMedBERT", "ScalarMix"]
DEFAULT_EST_SEC = {
    "PubMedBERT": 38 * 60,   # conservative (> ~31m BERT-base)
    "ScalarMix": 58 * 60,    # conservative (> ~51m DeBERTa-v3-base)
}
MAX_HOURS = 8.90  # strict safety cap under 9.0 GPU hours
MAX_SECONDS = MAX_HOURS * 3600.0


def write_status(state: dict) -> None:
    with open(STATUS_PATH, "w", encoding="utf-8") as f:
        json.dump(state, f, indent=2)


def main() -> None:
    suite_start = time.time()
    completed = []
    skipped = []
    pending = []
    observed_sec = {"PubMedBERT": [], "ScalarMix": []}

    plan = [(v, s) for v in VARIANTS for s in SEEDS]
    status = {
        "started_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "max_hours": MAX_HOURS,
        "status": "RUNNING",
        "completed_in_this_job": completed,
        "skipped_already_done": skipped,
        "pending_budget_or_error": pending,
        "elapsed_hours": 0.0,
        "error": None,
    }
    write_status(status)

    for idx, (variant, seed) in enumerate(plan):
        run_name = f"{variant}_seed{seed}"
        metrics_file = os.path.join(OUT_DIR, run_name, "metrics.json")
        if os.path.exists(metrics_file):
            print(f"[SKIP-PRE] {run_name} already exists.", flush=True)
            skipped.append(run_name)
            with open(metrics_file, "r", encoding="utf-8") as f:
                m = json.load(f)
            observed_sec[variant].append(float(m.get("train_seconds", DEFAULT_EST_SEC[variant])))
            continue

        elapsed = time.time() - suite_start
        remaining = MAX_SECONDS - elapsed
        if observed_sec[variant]:
            est = max(observed_sec[variant]) * 1.12 + 120.0
        else:
            est = DEFAULT_EST_SEC[variant]

        if remaining < est:
            msg = (
                f"[BUDGET_STOP] Remaining {remaining/3600:.2f}h < estimated {est/3600:.2f}h "
                f"for {run_name}. Stopping without starting incomplete run."
            )
            print(msg, flush=True)
            pending.extend(f"{v}_seed{s}" for v, s in plan[idx:])
            status.update({
                "status": "STOPPED_BUDGET",
                "finished_at": time.strftime("%Y-%m-%d %H:%M:%S"),
                "elapsed_hours": round(elapsed / 3600.0, 4),
                "completed_in_this_job": completed,
                "skipped_already_done": skipped,
                "pending_budget_or_error": pending,
            })
            write_status(status)
            return

        print(f"\n=== [{time.strftime('%H:%M:%S')}] Starting {run_name} (est {est/60:.1f}m, rem {remaining/3600:.2f}h) ===", flush=True)
        try:
            res = run_single_experiment(
                csv_path=CSV_PATH,
                variant=variant,
                seed=seed,
                output_dir=OUT_DIR,
                batch_size=8,
                max_length=512,
                stage1_epochs=3,
                stage2_epochs=1,
                encoder_lr=5e-6,
                head_lr=1.5e-5,
                weight_decay=0.01,
                grad_clip=1.0,
                use_bf16=True,
                allow_tf32=False,
                log_every_steps=1000,
            )
        except Exception as exc:
            tb = traceback.format_exc()
            print(f"[ERROR] {run_name} failed:\n{tb}", flush=True)
            pending.extend(f"{v}_seed{s}" for v, s in plan[idx:])
            status.update({
                "status": "ERROR",
                "finished_at": time.strftime("%Y-%m-%d %H:%M:%S"),
                "elapsed_hours": round((time.time() - suite_start) / 3600.0, 4),
                "completed_in_this_job": completed,
                "skipped_already_done": skipped,
                "pending_budget_or_error": pending,
                "error": f"{run_name}: {exc}",
                "traceback": tb,
            })
            write_status(status)
            sys.exit(1)

        completed.append(run_name)
        observed_sec[variant].append(float(res.get("train_seconds", est)))
        tm = res["test_metrics"]
        print(
            f"[DONE] {run_name}: Acc={tm['accuracy']:.2f}% | MF1={tm['macro_f1']:.2f}% "
            f"| NeuF1={tm['per_class']['Neutral']['f1']:.2f}% | Time={res['train_seconds']/60:.1f}m",
            flush=True,
        )
        status.update({
            "elapsed_hours": round((time.time() - suite_start) / 3600.0, 4),
            "completed_in_this_job": completed,
            "skipped_already_done": skipped,
        })
        write_status(status)

    elapsed = time.time() - suite_start
    status.update({
        "status": "COMPLETED_ALL",
        "finished_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "elapsed_hours": round(elapsed / 3600.0, 4),
        "completed_in_this_job": completed,
        "skipped_already_done": skipped,
        "pending_budget_or_error": [],
    })
    write_status(status)
    print(f"\nTODAY SUITE COMPLETE in {elapsed/3600:.2f} hours!", flush=True)


if __name__ == "__main__":
    main()
