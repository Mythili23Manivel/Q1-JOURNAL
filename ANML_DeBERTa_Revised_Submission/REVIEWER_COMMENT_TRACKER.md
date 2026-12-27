# Reviewer Comment Tracker & Final Status

**Single Source of Truth:** `results.csv` (`67` verified runs: `50` five-seed Drugs.com runs across 10 models, `7` seed-42 exploratory runs, and `10` zero-shot WebMD runs across `N = 248,383` cleaned reviews).  
**GPU Budget Used:** `11.58h` (overnight Task 1b) + `8.83h` (Dec 25 suite) = **`20.41h` / `24.00h`** (`3.59h` remaining).  
**Not Executed (Disclosed):** `InputAttn` (5 seeds; requires `~4.5h > 3.59h` remaining), omitted per GPU budget cap and disclosed in Sec. 4.5 Limitations & `RESPONSE_TO_REVIEWERS.docx`.  
**Multiple Comparisons:** Step-down Holm–Bonferroni correction applied across `m = 12` Table 5 comparisons (`E0 vs. RoBERTa` MF1 `p = 0.0317` -> `p_holm = 0.2857`; Acc `p = 0.0089` -> `p_holm = 0.0803`, non-significant). All `"parity"` / `"equivalent"` claims replaced with `"no detectable difference"`.

- `R1-1` Clinical framing & prototype safeguards -> **Done** (Title revised, Table 9, Sec. 4.6 Demonstration)
- `R1-2` Mild imbalance framing & CW/LS rationale -> **Done** (`E4_plain_CE` 5-seed + `CW_only`/`LS_only` seed-42 + Sec. 3.4)
- `R1-3` Neutral P/R, error breakdown & soft/ordinal discussion -> **Done** (Sec. 4.4, Table 8, `Neutral_Error_Sample_100.xlsx`)
- `R1-4` Rating-derived label provenance -> **Done** (100% deterministic `1–4 / 5–7 / 8–10` verified in Sec. 3.1)
- `R1-5` Layer selection `(8,10,12)` sensitivity -> **Done** (Table 7, Fig. 5b; disclosed a priori in Sec. 3.4)
- `R1-6` Remove `"Adaptive"` from title -> **Done** (`Learned-Weight Multi-Layer DeBERTa...`)
- `R1-7` Effect size, practical significance & discordant counts (`627` vs `609`) -> **Done** (Sec. 4.1)
- `R1-8` Cumulative `E0–E4` limitation & leave-one-out discussion -> **Done** (Sec. 4.3)
- `R1-9` Explicit positioning vs. `[28]–[30], [51]` -> **Done** (Sec. 2.3)
- `R1-10` Move prototype to Demonstration subsection with user/interface/workflow/safeguards -> **Done** (Sec. 4.6)
- `R1-11` Incorporate suggested 2026 DOIs -> **Done** (`[59]` `doi:10.1007/s43681-026-01144-w` cited in Sec. 4.6 for user-centric AI consent governance; `[60]` `doi:10.1109/icivc70586.2026.11686729` cited in Sec. 2.2 alongside clinical imaging scope studies)
- `R1-M1..M7` Abstract Neutral P/R, Eq. (1) multi-class trace, params (+2.74%), verified runtime versions, Macro F1 promoted ahead of Acc/WF1, compute time, grouped citation breakout -> **Done**
- `R2-1..R2-7` Novelty/ScalarMix/PubMedBERT, `[56]–[58]` XAI fusion citations, uniform gates + omitted InputAttn limitation, layer sensitivity, ablation clarity, CW vs LS, WebMD external test -> **Done** (`InputAttn` disclosed as not run)
- `R3-1..R3-4` Five seeds, `E4-FL`, baseline/hyperparameter disclosure, reframed claims + missing 89.66% disclosure + cover letter -> **Done**
