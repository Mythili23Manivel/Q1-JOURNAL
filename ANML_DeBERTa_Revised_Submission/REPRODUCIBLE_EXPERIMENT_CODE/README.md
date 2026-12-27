# Reproducible Experiment Code for ANML-DeBERTa Revision

This directory contains the clean, reproducible PyTorch + HuggingFace Transformers codebase implementing the verified methodology, the `E0–E4` ablation configurations, the Reviewer 3 `E4-FL` (Final-Layer-Only) control, and the 5-seed (`42, 123, 2024, 2025, 3407`) evaluation pipeline.

## Files

- `data_utils.py`: Exact deduplication (`161,297 -> 112,329`), runtime verification of `rating -> sentiment` mapping (`1–4 Neg, 5–7 Neu, 8–10 Pos`), and stratified 72:8:20 split (`80,876 / 8,987 / 22,466` with `split_seed=42`) matching Manuscript Tables 1 and 2.
- `models.py`: Unified `ANMLDeBERTaClassifier` supporting `E0`, `E1`, `E2`, `E3`, `E3_noncum`, `E4-FL` (alias `FL`), and `E4` (`ANML-DeBERTa`).
- `train_eval.py`: Two-stage 4-epoch training (`3 + 1` epochs, FP32, AdamW, `encoder_lr=5e-6`, `head_lr=1.5e-5`, validation Macro-F1 checkpoint selection) with per-epoch resume (`latest_checkpoint.pt`), explicit `config.json`, `confusion_matrix.csv`, `test_predictions.csv`, and prediction-derived `metrics.json`.
- `analyze_multi_seed.py`: Recomputes all test metrics directly from `test_predictions.csv`, aggregates all completed runs into `MULTI_SEED_RESULTS.xlsx` with Mean ± SD, and computes paired statistical tests (exact McNemar, paired permutation, 10,000 paired bootstrap CIs).
- `generate_figures.py`: Generates corrected Figure 1 & Figure 2, verified seed-42 summary figures, and (once GPU runs complete) multi-seed Mean ± SD and empirical step-wise ROC curves.

## Running on GPU (Linux / Google Colab)

```bash
pip install -r requirements.txt
python train_eval.py \
  --csv_path /content/drive/MyDrive/q1_journal/drug_reviews_with_sentiment.csv \
  --output_dir /content/drive/MyDrive/q1_journal/ANML_DeBERTa_Revised_Submission/COLAB_MULTI_SEED_OUTPUTS \
  --variants E0 E3 E4-FL E4 \
  --seeds 42 123 2024 2025 3407

python analyze_multi_seed.py \
  --results_dir /content/drive/MyDrive/q1_journal/multi_seed_outputs \
  --out_xlsx /content/drive/MyDrive/q1_journal/MULTI_SEED_RESULTS.xlsx

python generate_figures.py \
  --out_dir /content/drive/MyDrive/q1_journal/PUBLICATION_QUALITY_FIGURES \
  --results_dir /content/drive/MyDrive/q1_journal/multi_seed_outputs
```
