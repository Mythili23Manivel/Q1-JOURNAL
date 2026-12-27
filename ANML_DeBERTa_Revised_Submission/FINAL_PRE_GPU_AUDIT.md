# Final Pre-GPU Audit Report — `ANML_DeBERTa_Revised_Submission`

**Audit Date:** 2026-12-16  
**Scope:** Complete pre-execution audit of `REPRODUCIBLE_EXPERIMENT_CODE/`, `GOOGLE_COLAB_NOTEBOOKS/`, `EXPERIMENT_CONFIGURATION_MATRIX.xlsx`, `MULTI_SEED_RESULTS.xlsx`, `PUBLICATION_QUALITY_FIGURES/`, and `REVISED_ANML_DeBERTa_Manuscript.docx` (no GPU experiments started).

---

## Executive Readiness Summary

- **4 blockers uncovered during audit were fixed directly in the codebase and notebooks** before recommending GPU execution:
  1. Variant naming unified from `FL` to `E4-FL` across `models.py`, `train_eval.py`, `analyze_multi_seed.py`, `generate_figures.py`, `01_ANML_DeBERTa_MultiSeed_Experiments.ipynb`, `EXPERIMENT_CONFIGURATION_MATRIX.xlsx`, `REVISED_ANML_DeBERTa_Manuscript.docx`, and `RESPONSE_TO_REVIEWERS.docx` (with `"FL"` retained as backward-compatible alias).
  2. Added per-epoch `latest_checkpoint.pt` resume + `weights_only` explicit PyTorch 2.6+ compatibility + `TOKENIZERS_PARALLELISM=false` + deterministic `worker_init_fn` + `pin_memory=torch.cuda.is_available()` in `train_eval.py`.
  3. Protected Google Colab's CUDA-matched `torch` installation (removed blind `pip install -r requirements.txt` overwrite of `torch` inside Notebooks 1 & 3) and added explicit `assert torch.cuda.is_available()` GPU guards.
  4. Added runtime prediction-derived metric recomputation in `train_eval.py` and `analyze_multi_seed.py` (computing all metrics strictly from saved `test_predictions.csv`), explicit `config.json` and `confusion_matrix.csv` exports, and runtime `rating -> sentiment` verification in `data_utils.py`.
- **Remaining non-blocking local issue:** `MULTI_SEED_RESULTS.xlsx` is currently open in Microsoft Excel (`~$MULTI_SEED_RESULTS.xlsx` lock file present), so its local template still displays `"FL"` instead of `"E4-FL"`; closing Excel locally or running Notebook 2 on Google Colab automatically regenerates it with `"E4-FL"`.

---

## Detailed Audit Checklist (Items 1–12)

### 1. Implementations of `E0`, `E1`, `E2`, `E3`, `E4`, and `E4-FL` vs Model Code
- **Status:** **PASS** (after fixing `FL -> E4-FL` naming blocker).
- Verified via `models.py` (`ANMLDeBERTaClassifier`) and CPU instantiation checks (`audit_verify_all.py`):
  - `E0`: `184,227,075` trainable params (`184,224,768` encoder + `2,307` linear `[CLS]` classifier).
  - `E1`: `187,334,790` trainable params (`3` layer projections + `3` token attention poolers + fixed `1/3` sum + `ClassificationHead(768->768->384->3)`).
  - `E2`: `187,334,793` trainable params (`E1` + `3` learnable scalar `layer_gates`).
  - `E3` (cumulative default): `187,334,793` trainable params (`E2` architecture + class-weighted label-smoothed loss in `train_eval.py`). Optional `E3_noncum` (`184,227,075` params) is also implemented for full transparency.
  - `E4-FL`: `187,036,036` trainable params (`1` layer projection + `1` token attention pooler on `hidden_states[-1]` + `ResidualRefinementBlock` + `post_norm` + `ClassificationHead(768->768->384->3)` + CW/LS loss).
  - `E4`: `189,256,714` trainable params (`3` layer projections + `3` layer attention poolers + `3` global gates + `fusion_norm` + `ResidualRefinementBlock` + `final_attn` on `hidden_states[-1]` + `concat_norm(1536)` + `ClassificationHead(1536->768->384->3)` + CW/LS loss).

### 2. Component Verification Matrix Across Configurations
- **Status:** **PASS**
- Confirmed directly in `models.py` (`lines 127–253`) and `train_eval.py` (`lines 123–128`):

| Component | `E0` | `E1` | `E2` | `E3` (Cumulative) | `E3_noncum` (Optional) | `E4-FL` | `E4` |
|---|---|---|---|---|---|---|---|
| Intermediate layers `8, 10, 12` | No (`L12 [CLS]`) | Yes | Yes | Yes | No (`L12 [CLS]`) | No (`L12` only) | Yes (`8, 10, 12` + `L12`) |
| Token attention pooling | No | Yes (`×3`) | Yes (`×3`) | Yes (`×3`) | No | Yes (`×1` on `L12`) | Yes (`×4`: `8,10,12` + `L12`) |
| Globally learned layer weights | No | No (fixed `1/3`) | Yes (`softmax`) | Yes (`softmax`) | No | No | Yes (`softmax`) |
| Class-weighted loss `[0.97, 1.06, 0.95]` | No | No | No | Yes | Yes | Yes | Yes |
| Label smoothing (`0.01`) | No | No | No | Yes | Yes | Yes | Yes |
| Residual refinement (`768->768->768`) | No | No | No | No | No | Yes | Yes |
| Final-layer representation | `[CLS]` only | Via `L12` in fusion | Via `L12` in fusion | Via `L12` in fusion | `[CLS]` only | Attention-pooled `L12` only | Dedicated attention-pooled `L12` concat (`1,536-d`) |

### 3. Confirm `E4-FL` is Genuinely Final-Layer-Only
- **Status:** **PASS**
- Verified in `models.py` (`lines 131–138, 221–225`) and asserted in `audit_verify_all.py`: `E4-FL` instantiates no `layer_projs` for layers 8/10/12 and no `layer_gates`; its `forward()` reads solely `hidden_states[-1]` (encoder layer 12). Note that `E4-FL` applies `LayerProjection` before `TokenAttentionPooling` on layer 12 (resulting in `768-d` output vs `E4`'s `1,536-d` concatenation), which preserves the projection + attention pooling + residual + 2-hidden-layer MLP + CW/LS training recipe without accessing any intermediate layer.

### 4. Fixed Train, Validation, and Test Partitions Across `E0, E3, E4, E4-FL`
- **Status:** **PASS**
- `train_eval.py` calls `load_and_clean_dataset(csv_path)` and `make_stratified_splits(df, split_seed=42)` identically for every run (`80,876 / 8,987 / 22,466`), and writes `splits/train_ids.csv`, `splits/val_ids.csv`, `splits/test_ids.csv`. Verified in `audit_verify_all.py` that `test_ids` are bit-for-bit identical across repeated calls.

### 5. Confirm Five Random Seeds
- **Status:** **PASS**
- Both `train_eval.py` (`--seeds` default `[42, 123, 2024, 2025, 3407]`), `analyze_multi_seed.py` (`SEEDS = [42, 123, 2024, 2025, 3407]`), and `01_ANML_DeBERTa_MultiSeed_Experiments.ipynb` (`SEEDS = [42, 123, 2024, 2025, 3407]`) use the exact five seeds across `["E0", "E3", "E4-FL", "E4"]` (20 runs total).

### 6. Training Randomness Changes Without Changing Evaluation Data
- **Status:** **PASS**
- `set_seed(seed)` seeds Python `random`, `numpy`, `torch`, CUDA, and `DataLoader(generator=gen, worker_init_fn=make_worker_init_fn(seed))` for non-backbone head initialization, dropout masks, and training batch order, while `split_seed=42` remains decoupled and constant across all 20 runs (`val_loader` and `test_loader` use `shuffle=False`).

### 7. Checkpoint Selection Uses Validation Data Only
- **Status:** **PASS**
- Verified in `train_eval.py` (`lines 221–258`): `best_model.pt` is updated strictly when `val_metrics["macro_f1"] > best_val_f1` on `val_loader`. `test_loader` is evaluated once after training finishes using `best_model.pt`.

### 8. Every Run Saves Config, Predictions, Confusion Matrix, Metrics, Checkpoint & Timing
- **Status:** **PASS** (after fixing `train_eval.py` to export standalone `config.json` and `confusion_matrix.csv` alongside `best_model.pt`, `epoch3_checkpoint.pt`, `latest_checkpoint.pt`, `test_predictions.csv`, and `metrics.json` containing `train_seconds` and `test_infer_seconds`).

### 9. All Metrics Calculated From Saved Predictions, Not Manually Entered
- **Status:** **PASS** (after fixing `train_eval.py` and `analyze_multi_seed.py`):
  - `train_eval.py` writes `test_predictions.csv` first, reads it back from disk, and calls `compute_all_metrics(...)` on the saved `y_true` and `[prob_neg, prob_neu, prob_pos]` columns.
  - `analyze_multi_seed.py` calls `recompute_metrics_from_predictions_csv(ppath)` directly from each run's `test_predictions.csv` and asserts agreement with `metrics.json` before populating `MULTI_SEED_RESULTS.xlsx`.
  - **Local File Lock (`NEEDS CORRECTION` before local Excel use):** `MULTI_SEED_RESULTS.xlsx` was open in Excel during regeneration (`~$MULTI_SEED_RESULTS.xlsx` lock), so its local copy still reflects the pre-rename `FL` label; closing Excel and re-running `analyze_multi_seed.py` (or running Notebook 2 on Colab) resolves this immediately.

### 10. Google Colab GPU Compatibility, Package Versions & Paths
- **Status:** **PASS** (after fixing Notebook 1–3 blockers):
  - Notebooks 1 and 3 now verify `assert torch.cuda.is_available()` before running, install `transformers sentencepiece protobuf openpyxl tqdm` without overwriting Colab's CUDA-matched `torch`, and set `TOKENIZERS_PARALLELISM=false`.
  - **Colab Runtime Note (`NEEDS CORRECTION` / User Attention):** `drug_reviews_with_sentiment.csv` and `ANML_DeBERTa_Revised_Submission/` must be uploaded to `/content/drive/MyDrive/q1_journal/` (or `PROJECT_DIR` edited in Cell 2 of each notebook). Also note that at `batch_size=8`, `max_length=512`, `FP32` across 80,876 training rows × 4 epochs, each run takes ~2.5–3.5 hours on a Colab T4 (14.56 GB); running subsets of `VARIANTS`/`SEEDS` across Colab sessions is safe because per-epoch `latest_checkpoint.pt` and per-run `metrics.json` auto-resume on Google Drive.

### 11. Sentiment Labels Verified Against Ratings (`1–4 Neg, 5–7 Neu, 8–10 Pos`)
- **Status:** **PASS**
- Verified across all `161,297` raw rows in `drug_reviews_with_sentiment.csv` (`0` mismatches) and enforced at runtime by `verify_rating_sentiment_mapping(df)` in `data_utils.py`.

### 12. Discrepancies Between Original Manuscript Metrics & Recreated Code
- **Status:** **PASS** (documented transparently; zero fabricated metrics):
  1. **Missing original training scripts/checkpoints:** Original `.py`/`.ipynb` files are absent from `E:\q1_journal`, so minor library-version (`transformers 5.16.1` in Table 6 vs Colab's current release) or head-initialization differences may cause slight numerical variance when re-running seed 42.
  2. **Parameter count correction:** Original Table 4 reported `183,831,552` (backbone-only); recreated `E4` has `189,256,714` trainable parameters (`184,224,768` encoder + `5,031,946` ANML head).
  3. **E3 ablation ambiguity:** Original Sec. 3.7 vs Sec. 4.2 conflicted on cumulative vs non-cumulative `E3`; recreated code defaults `E3` to cumulative (`E2 + CW + LS`, `187,334,793` params) and provides `E3_noncum` (`184,227,075` params) as an explicit option.
  4. **Classification head dropout:** Original Sec. 3.6.5 did not specify dropout inside the classification MLP; recreated `ClassificationHead` uses `0.15` matching the residual block.
  5. **Table 14 Macro AUC rounding:** Averaging the rounded 2-decimal class AUCs gives `90.07%` (BERT) and `94.97%` (DeBERTa-v3-base) vs `90.08%` and `94.98%` in the original manuscript.
  6. **Unexecuted multi-seed metrics:** Original manuscript metrics are single-seed (`seed = 42`); `20`-run multi-seed and `E4-FL` comparisons remain `[PENDING]` until executed on Google Colab GPU.

---

## Final Recommendation

- **Code & Notebooks Status:** **READY FOR GOOGLE COLAB GPU EXECUTION** (all 4 code/notebook blockers fixed and CPU unit-tested).
- **One local housekeeping step before uploading to Google Drive:** Close `MULTI_SEED_RESULTS.xlsx` in Microsoft Excel and re-run `analyze_multi_seed.py` (or let Colab Notebook 2 overwrite it after GPU training) so its pending template reflects `E4-FL`.
