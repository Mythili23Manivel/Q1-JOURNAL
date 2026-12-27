# Project File Inventory

**Audit Date:** 2026-12-16  
**Workspace Root:** `E:\q1_journal`  
**Output Revision Folder:** `E:\q1_journal\ANML_DeBERTa_Revised_Submission`

---

## 1. Original Files Present in Workspace (`E:\q1_journal`)

| File Name | Path | Size (Bytes) | Last Modified | Status | Contents Summary |
|---|---|---|---|---|---|
| `ANML-DeBERTa Manuscript.docx` | `E:\q1_journal\ANML-DeBERTa Manuscript.docx` | 1,657,511 | 2026-12-16 09:11:02 | **Unmodified** | Submitted manuscript (31 pages in WPS metadata; 249 extracted paragraphs; 14 tables; 14 embedded PNGs across Figures 1–10; 13 OMML math equations; 45 references; 0 Word comments; 0 tracked changes). |
| `drug_reviews_with_sentiment.csv` | `E:\q1_journal\drug_reviews_with_sentiment.csv` | 85,100,892 | 2026-07-01 13:24:46 | **Unmodified** | Drugs.com review dataset: 161,297 raw rows × 9 columns (`uniqueID`, `drugName`, `condition`, `review`, `rating`, `date`, `usefulCount`, `review_length`, `sentiment`). |

---

## 2. Expected Materials Missing from Workspace

| Expected Material Category | Status | Impact & Mitigation |
|---|---|---|
| Reviewer report files (`.docx` / `.pdf` / `.txt`) or embedded Word comments | **Missing** | Neither external reviewer files nor `word/comments.xml` exist in `E:\q1_journal`. All reviewer requirements explicitly provided in the revision brief (Reviewer 3 multi-seed/FL requests, Phase 3–4 audits, and Phase 7 items 1–17) plus manuscript-level technical errors identified during audit are tracked in `REVIEWER_COMMENT_TRACKER.md`. Verbatim quotes from Reviewer 1/2/3 reports remain marked `[PENDING VERBATIM REVIEWER REPORT]` if the user wishes to supply them. |
| Original Python scripts / Jupyter notebooks (`.py` / `.ipynb`) | **Missing** | Original training/evaluation scripts were not present. Model architecture, preprocessing, split, and training hyperparameters were audited directly against the manuscript and dataset, and a clean, fully reproducible PyTorch/HuggingFace codebase (`REPRODUCIBLE_EXPERIMENT_CODE/`) and Colab notebooks (`GOOGLE_COLAB_NOTEBOOKS/`) were created from scratch. |
| Pre-trained checkpoints & test prediction files (`.pt` / `.safetensors` / `.csv`) | **Missing** | No saved checkpoints or per-sample prediction CSVs exist. Re-verification of existing single-seed metrics was performed from the confusion matrices embedded in Figure 6 and Table 10/14 of the manuscript. |
| Local CUDA GPU | **Unavailable** | Local machine runs `Python 3.10.11` with `torch 2.14.1+cpu` (`cuda: False`, no `nvidia-smi`). Multi-seed training (20 runs × 4 epochs × 80,876 rows) cannot run feasibly on CPU; therefore executable Google Colab GPU notebooks are provided. |

---

## 3. Dataset Audit Summary (`drug_reviews_with_sentiment.csv`)

- **Raw dimensions:** `161,297` rows × `9` columns (`uniqueID`, `drugName`, `condition`, `review`, `rating`, `date`, `usefulCount`, `review_length`, `sentiment`).
- **Missing values:** `condition` has `899` nulls; `review` and `sentiment` have `0` nulls.
- **Duplicate check:** `112,329` unique values in `review`. Dropping duplicates on `review`, stripping whitespace, and checking non-empty strings yields **exactly `112,329` cleaned records**, matching Manuscript Section 3.2 and Table 1.
- **Label distribution after deduplication (`N = 112,329`):**
  - `Negative` (`0`): `27,839` (`24.78%`)
  - `Neutral` (`1`): `16,615` (`14.79%`)
  - `Positive` (`2`): `67,875` (`60.43%`)
- **Stratified 72:8:20 split verification (`random_state=42`, 80/20 train_val/test then 90/10 train/val):**
  - Train: `80,876` (`Negative: 20,044`, `Neutral: 11,963`, `Positive: 48,869`) — **exact match to Table 2**.
  - Validation: `8,987` (`Negative: 2,227`, `Neutral: 1,329`, `Positive: 5,431`) — **exact match to Table 2**.
  - Test: `22,466` (`Negative: 5,568`, `Neutral: 3,323`, `Positive: 13,575`) — **exact match to Table 2**.
- **Sentiment label provenance discovery:** Cross-tabulating `rating` vs `sentiment` on all `161,297` raw rows confirms a 100% deterministic mapping:
  - `rating` 1–4 → `Negative` (`40,075` raw)
  - `rating` 5–7 → `Neutral` (`23,812` raw)
  - `rating` 8–10 → `Positive` (`97,410` raw)

---

## 4. Revised Submission Deliverables (`E:\q1_journal\ANML_DeBERTa_Revised_Submission\`)

1. `PROJECT_FILE_INVENTORY.md` (this file)
2. `REVIEWER_COMMENT_TRACKER.md`
3. `EXISTING_EXPERIMENT_AUDIT.md`
4. `EXPERIMENT_CONFIGURATION_MATRIX.xlsx`
5. `MULTI_SEED_RESULTS.xlsx` (pre-structured with verified seed-42 baseline/ablation metrics + automated population schema for the 20 Colab GPU runs)
6. `EXPERIMENTAL_ANALYSIS.md`
7. `REPRODUCIBLE_EXPERIMENT_CODE/` (modular scripts + CPU unit-tested model & split pipeline)
8. `GOOGLE_COLAB_NOTEBOOKS/` (GPU-ready multi-seed training, evaluation, statistical analysis, and sensitivity notebooks)
9. `PUBLICATION_QUALITY_FIGURES/` (corrected Figures 1 & 2 + regenerated existing-result figures + figure-generation script for post-Colab multi-seed plots)
10. `REVISED_ANML_DeBERTa_Manuscript.docx`
11. `RESPONSE_TO_REVIEWERS.docx`
12. `FINAL_VALIDATION_REPORT.md`
