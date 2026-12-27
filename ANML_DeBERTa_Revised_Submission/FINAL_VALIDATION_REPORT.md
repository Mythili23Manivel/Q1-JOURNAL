# Final Validation & Package Integrity Report

- **Deliverables Verified Present:**
  - `REVISED_ANML_DeBERTa_Manuscript.docx` (Revised Q1 manuscript, 0 old results in tables/results, 0 revision notes, 'Adaptive' removed from title)
  - `RESPONSE_TO_REVIEWERS.docx` (Point-by-point response to Reviewers 1 [1–11 + Minor 1–7], 2 [1, 2a–c, 3–7], and 3 [1–4], including explicit disclosure of omitted `InputAttn`, missing initial scripts, and [59]–[60] inclusion)
  - `COVER_LETTER_TO_EDITOR.docx` & `.md` (Formal editorial disclosure of revised title, non-reproducibility of prior 89.66%/87.67% figures, GitHub URL, and multi-seed Holm-corrected findings)
  - `REFERENCE_VERIFICATION_TABLE.md` (All 60 cited references with DOI/arXiv links, source-abstract verification status, and supported claims)
  - `results.csv` (`67` prediction-verified experiment rows: 50 Drugs.com multi-seed + 7 Drugs.com seed-42 exploratory + 10 WebMD external)
  - `summary_and_stats.json` (5-seed Mean ± SD, 95% t-CIs, paired t/Wilcoxon, McNemar/bootstrap/permutation, ECE/Brier calibration, Neutral stratification)
  - `Neutral_Error_Sample_100.xlsx` & `.csv` (`100` randomly sampled `E4_seed42` Neutral errors for manual inspection)
  - `MULTI_SEED_RESULTS.xlsx` (4-sheet Excel workbook built directly from `results.csv`)
  - `PUBLICATION_QUALITY_FIGURES/` (8 freshly generated 300-DPI PNG figures, all old stale PNGs purged)
  - `CONSISTENCY_REPORT.md` (All structural and numeric verification checks `PASS`)
  - `REVIEWER_COMMENT_TRACKER.md` & `EXPERIMENTAL_ANALYSIS.md` (Synchronized to 67-run archive)

## GPU Budget Accounting (24.00h Cap)
- Overnight `Task 1b` (`DistilBERT`, `BERT`, `RoBERTa`, `E4_plain_CE` × 5 seeds): `11.58h`
- Dec 25 session (`PubMedBERT` × 5 + `ScalarMix` × 5 + seed-42 Drugs.com exact repro + WebMD `E0`/`E4` × 5): `8.83h`
- **Total Used:** `20.41h` / `24.00h` (`3.59h` remaining; `InputAttn` ~4.5h omitted without exceeding cap).