# Existing Experiment Audit

**Audit Date:** 2026-12-16  
**Audited Sources:**
- `E:\q1_journal\ANML-DeBERTa Manuscript.docx`
- `E:\q1_journal\drug_reviews_with_sentiment.csv`

---

## 1. Summary of Audit Outcome

- **Data split (`UNVERIFIED` membership):** Only aggregate class counts (`112,329` unique; `80,876 / 8,987 / 22,466` with per-class counts) in Manuscript Tables 1 and 2 match our deterministic deduplication + `seed=42` split. Because original split manifests and prediction `uniqueID` files are missing, **exact review-level split membership of the original `89.66%` / `87.67%` run is `UNVERIFIED`**.
- **Reported metrics vs Figure 6 (`UNVERIFIED` original evaluation code):** Within the original paper, metrics in Tables 7, 9–14 are mathematically consistent with the integer cell counts printed in Figure 6 (except binary Eq. 5 typo and 0.01 pp rounding in Table 14). However, **original evaluation code is missing (`UNVERIFIED`)**, so we cannot verify it was bug-free or identical to our recreated code.
- **FP32 vs BF16 (`LIMITED COMPARISON`):** Comparing our `E0_seed42` `FP32` run (`NVIDIA H200 NVL`: `82.42%` Acc) against `BF16` (`NVIDIA A100-PCIE-40GB`: `82.62%` Acc) spans only **one seed, one model (`E0`), and two different GPUs**, so hardware/precision effects across other variants remain unestablished.
- **LR schedule & unrecorded Stage-2 settings (`HYPOTHESIS`):** Original scripts, logs, Stage-2 LR/schedule, and exact baseline settings are absent (`UNVERIFIED`). Constant `lr=5e-6` without warmup/decay is a **hypothesis** (not an established cause) for the ~5–7 pp discrepancy.

---

## 2. Dataset & Split Verification (`drug_reviews_with_sentiment.csv`)

1. **Raw corpus:** `161,297` rows × `9` columns (`uniqueID`, `drugName`, `condition`, `review`, `rating`, `date`, `usefulCount`, `review_length`, `sentiment`).
2. **Preprocessing replication (Section 3.3):**
   - Drop missing `review`/`sentiment`: `161,297` rows (0 missing).
   - Drop duplicates on `review`: `112,329` rows.
   - Cast `review` to `str`, strip whitespace, drop empty strings, map `{Negative: 0, Neutral: 1, Positive: 2}`: `112,329` rows.
   - Final class distribution: `Negative = 27,839 (24.78%)`, `Neutral = 16,615 (14.79%)`, `Positive = 67,875 (60.43%)` → **Exact match to Table 1**.
3. **Stratified 72:8:20 split (`random_state=42`):**
   - Step 1: `train_test_split(df, test_size=0.20, random_state=42, stratify=label)` → `89,863` train_val / `22,466` test.
   - Step 2: `train_test_split(train_val, test_size=0.10, random_state=42, stratify=train_val.label)` → `80,876` train / `8,987` validation.
   - Per-class counts:
     - Train (`80,876`): Neg `20,044`, Neu `11,963`, Pos `48,869`.
     - Val (`8,987`): Neg `2,227`, Neu `1,329`, Pos `5,431`.
     - Test (`22,466`): Neg `5,568`, Neu `3,323`, Pos `13,575`.
   - **Exact match to Table 2.**
4. **Sentiment label provenance finding:**
   - Cross-tabulating `rating` (1–10) against `sentiment` across all `161,297` raw rows shows zero exceptions:
     - Ratings `1–4` → `100% Negative` (`40,075` raw)
     - Ratings `5–7` → `100% Neutral` (`23,812` raw)
     - Ratings `8–10` → `100% Positive` (`97,410` raw)
   - **Audit Finding:** Although Section 3.2 states *"The provided sentiment label was used as the target and was not re-derived from the ratings"*, the pre-existing `sentiment` column in `drug_reviews_with_sentiment.csv` is itself a deterministic rating-binning proxy rather than an independent human text annotation. This must be explicitly stated in Section 3.2 and Limitations.

---

## 3. Verification of Reported Metrics from Figure 6 Confusion Matrices

Recomputing all precision, recall, F1, accuracy, and error counts directly from the integer cell counts shown in Figure 6 (`N = 22,466`):

| Model | Confusion Matrix `[Neg, Neu, Pos]` Rows | Recomputed Acc (%) | Manuscript Acc (%) | Recomputed W-F1 (%) | Manuscript W-F1 (%) | Recomputed M-F1 (%) | Manuscript M-F1 (%) |
|---|---|---|---|---|---|---|---|
| `BERT-base-uncased` | `[4796,574,198] / [1026,1311,986] / [568,1161,11846]` | `79.9119` (`79.91`) | `79.91` | `79.7783` (`79.78`) | `79.78` | `70.1444` (`70.14`) | `70.14` |
| `DistilBERT` | `[4928,460,180] / [668,1648,1007] / [197,579,12799]` | `86.2414` (`86.24`) | `86.24` | `85.7337` (`85.73`) | `85.73` | `78.1575` (`78.16`) | `78.16` |
| `RoBERTa` | `[4985,470,113] / [598,1806,919] / [154,567,12854]` | `87.4432` (`87.44`) | `87.44` | `87.0894` (`87.09`) | `87.09` | `80.1289` (`80.13`) | `80.13` |
| `DeBERTa-v3-base` | `[4895,581,92] / [468,1989,866] / [117,647,12811]` | `87.6658` (`87.67`) | `87.67` | `87.5783` (`87.58`) | `87.58` | `81.0472` (`81.05`) | `81.05` |
| `ANML-DeBERTa` | `[5117,369,82] / [501,2121,701] / [99,570,12906]` | `89.6644` (`89.66`) | `89.66` | `89.5124` (`89.51`) | `89.51` | `83.9396` (`83.94`) | `83.94` |

- **Paired McNemar & Table 10 check:**
  - `DeBERTa-v3-base` total correct = `4895 + 1989 + 12811 = 19,695` (`19,129 + 566 = 19,695`).
  - `ANML-DeBERTa` total correct = `5117 + 2121 + 12906 = 20,144` (`19,129 + 1,015 = 20,144`).
  - Net gain = `1,015 - 566 = 449` (`+1.9986 pp`).
  - Exact two-sided binomial McNemar test (`binomtest(566, 1581, 0.5)`) = `7.9295 × 10^-30` → **matches `7.93 × 10^-30` in Section 4.3**.
- **Table 14 Macro AUC check:**
  - Averaging the 2-decimal class AUCs in Table 14 yields `90.07%` for BERT (table reports `90.08%`) and `94.97%` for DeBERTa-v3-base (table reports `94.98%`). This 0.01 pp difference is a standard rounding effect from averaging unrounded AUCs in code before rounding to two decimals.

---

## 4. Technical Inconsistencies, Gaps & Unsupported Details Identified

1. **Parameter count error (`183,831,552`):**
   - Table 4 and Section 3.6 report `183,831,552 trainable parameters` for ANML-DeBERTa.
   - Structural verification of `microsoft/deberta-v3-base` shows `~183.83M` parameters belong to the **DeBERTa-v3-base encoder backbone alone**.
   - Adding the ANML head described in Table 4 (3 layer projections `768→768 + LN`, 4 token attention pooling blocks `768→192→1`, 3 global scalar gates, fusion `LN`, residual MLP `768→768→768`, concat `LN(1536)`, and classification head `1536→768→384→3`) adds **`5,031,946` trainable parameters** (`~188.86M` total; or `~187.38M` if projection/attention were shared across layers).
2. **Multi-class Accuracy formula error (Equation 5):**
   - Currently prints the binary classification formula `Accuracy = (TP + TN) / N`, which is invalid for a 3-class problem. Corrected to `Accuracy = (1/N) * sum_{c=1}^3 TP_c`.
3. **E0–E4 Ablation ambiguity (Section 3.7, Section 4.2, Table 8):**
   - Section 3.7 describes `E0–E4` as adding components cumulatively, yet `E1` (+Multi-Layer Fusion), `E2` (+Learned Layer Weighting), `E3` (+Class-Weighted, Label-Smoothed Objective) omit mention of **Residual Refinement** and **Final-Layer Concatenation + Attention Pooling**, which appear only when jumping to `E4` (+1.89 pp accuracy, +2.04 pp macro F1 over E3). Furthermore, Section 3.7 list item `E3: DeBERTa + Class-weighted Label-smoothing` sounds non-cumulative. Because original scripts are absent, this ambiguity is documented transparently in `EXPERIMENT_CONFIGURATION_MATRIX.xlsx` and explicitly resolved in our reproducible code.
4. **Class weights `[0.97, 1.06, 0.95]` justification:**
   - Standard `sklearn` balanced weights on training split are `[1.3450, 2.2535, 0.5517]`; sqrt-inverse-frequency normalized weights are `[1.0222, 1.3231, 0.6547]`. Thus `[0.97, 1.06, 0.95]` is a mildly damped, empirically selected weighting scheme that slightly emphasizes Neutral (`1.06`) without severely downweighting Positive (`0.95`).
5. **Figure 1 (`image1.png`) errors:**
   - States `(22,466 records)` under Input Data (only the test split size).
   - States `Tokenization (WordPiece / BPE)` instead of DeBERTa-v3's `SentencePiece` tokenizer (vocab `128,100`).
   - Step 3.3 labels the weighted multi-layer sum as `Concatenate / Fuse`, confusing it with the Step 4 concatenation of the refined fused vector and the pooled final layer (`1,536` dims).
6. **Figure 2 (`image2.png`) typo:**
   - Box 3 states `N = 112,339` instead of `N = 112,329`.
7. **Figure 8 (`image8.png`) ROC curve appearance:**
   - Curves appear unnaturally smooth for empirical 22,466-sample step curves. Because original prediction probability arrays are absent, `generate_figures.py` will plot true empirical step-wise ROC curves from saved probability outputs once the Colab GPU runs finish.
8. **Single-seed limitation & missing `FL` variant:**
   - All existing numbers are from a single seed (`42`), and no Final-Layer-Only (`FL`) architecture control was run.
9. **Incomplete references & declarations:**
   - Missing first initials in References `[5]`, `[7]`, `[24]`, `[25]`, `[26]`, `[32]`; Declarations say `Code availability: Not applicable` and `Datasets ... not publicly available` despite using the public Drugs.com corpus (`Gräßer et al., 2018`).
