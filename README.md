# Learned-Weight Multi-Layer DeBERTa for Three-Class Drug Review Sentiment Classification

Revision repository and reproducibility archive for:

> **Learned-Weight Multi-Layer DeBERTa for Three-Class Drug Review Sentiment Classification: A Multi-Seed Empirical Study and Cross-Platform Evaluation**

## Repository Contents

- `ANML_DeBERTa_Revised_Submission/`
  - `REVISED_ANML_DeBERTa_Manuscript.docx` — Revised Q1 manuscript (`Times New Roman`, publication-formatted Word document)
  - `RESPONSE_TO_REVIEWERS.docx` — Point-by-point response letter addressing all reviewer comments (`R1-1`–`R1-11`, `R1-M1`–`R1-M7`, `R2-1`–`R2-7`, `R3-1`–`R3-4`)
  - `COVER_LETTER_TO_EDITOR.docx` / `COVER_LETTER_TO_EDITOR.md` — Editorial cover letter documenting the full multi-seed rerun and transparency disclosure
  - `REPRODUCIBLE_EXPERIMENT_CODE/` — Modular PyTorch training, ablation, layer-sensitivity, WebMD zero-shot evaluation, and statistical analysis scripts
  - `COLAB_MULTI_SEED_OUTPUTS/` — Per-seed predictions, confusion matrices, metrics JSONs, and run logs (`67` total runs aggregated into `results.csv`)
  - `COLAB_LAYER_SENSITIVITY_OUTPUTS/` — Layer-selection sensitivity outputs (seed 42)
  - `COLAB_WEBMD_OUTPUTS/` — Cross-platform WebMD external evaluation predictions and metrics (5 seeds, zero-shot `E0` vs. `E4`)
  - `PUBLICATION_QUALITY_FIGURES/` — Vector/high-DPI figures (`Figure_1`–`Figure_8`) generated directly from `results.csv` and saved predictions
  - `results.csv` & `summary_and_stats.json` — Single-source-of-truth experimental results and Holm-Bonferroni paired statistical summaries
  - `MULTI_SEED_RESULTS.xlsx` & `Neutral_Error_Sample_100.xlsx` — Aggregated multi-seed spreadsheets and 100-review Neutral error audit sample
  - `CONSISTENCY_REPORT.md` & `REFERENCE_VERIFICATION_TABLE.md` — Automated numeric/editorial consistency audit and 60-reference verification ledger
- `webmd_conflicts_audit.json` — Conflicting WebMD duplicate-text audit record (`560` conflicting reviews removed from `248,943` deduplicated records to obtain `248,383` evaluation reviews)

## Verification Summary

All tables, figures, manuscript statistics, response letter values, and cover letter numbers are generated programmatically from `results.csv` (`67` rows), `summary_and_stats.json`, and `webmd_conflicts_audit.json`, verified with `CONSISTENCY_REPORT.md` (`ALL CHECKS PASSED`).
