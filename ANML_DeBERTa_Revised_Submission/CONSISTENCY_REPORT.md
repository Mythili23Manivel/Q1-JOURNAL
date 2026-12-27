# Manuscript, Response Letter & Cover Letter Consistency Report

**Overall Status:** `ALL CHECKS PASSED`
**Single Source of Truth:** `results.csv` (`67` rows) + `summary_and_stats.json` + `webmd_conflicts_audit.json`

## Structural, Statistical & Editorial Gate Checks

- **PASS** `Title omits 'Adaptive'`: Learned-Weight Multi-Layer DeBERTa for Three-Class Drug Review Sentiment Classification: A Multi-Seed Empirical Study and Cross-Platform Evaluation
- **PASS** `Zero reviewer IDs, revision history, or 89.66/87.67 inside Manuscript`: hits=[]
- **PASS** `Zero internal tool/log notes in Response & Cover Letters`: hits=[]
- **PASS** `Abstract word count <= 280 words`: word_count=265
- **PASS** `Zero single-seed significance claims in Manuscript, Response & Figure 5`: text_hits=[], fig_hits=[]
- **PASS** `Exact E0 recalls (84.02%/45.77%/91.51%) in Abstract & Sec. 4.1 (zero stale 80.58/90.26)`: Verified 84.02%/45.77%/91.51%
- **PASS** `Head LR difference (1.5e-5 vs. 5e-6 / 3x) disclosed in Manuscript, Response & Cover`: Verified Sec. 3.4, Sec. 4.1, Sec. 4.5, R3-3 & Cover Letter
- **PASS** `Zero 'parity' claims across Manuscript, Response Letter, and Cover Letter`: hits=0
- **PASS** `'no detectable difference' present in Manuscript, Response Letter, and Cover Letter`: Verified across all 3 documents
- **PASS** `Zero stale submission numbers (83.94/66.46/184,224,768/etc.) in MS/Resp/Cover`: found=[]
- **PASS** `89.66% absent from Manuscript & disclosed cleanly in Response & Cover Letters`: ms_table_hits=False, ms_para_hits=0
- **PASS** `Holm-Bonferroni adjusted E0 vs. RoBERTa p_holm (0.2857 MF1 / 0.0803 Acc) in MS, Resp & Cover`: mf1_holm=0.2857, acc_holm=0.0803
- **PASS** `Gates stayed near initial values & possible undertraining listed in Manuscript Limitations, Response & Cover`: Verified Sec. 4.5 Limitation (3), R2-3, Cover Letter & zero 'converged uniform' phrases
- **PASS** `All 31 reviewer IDs (R1-1..11, R1-M1..7, R2-1, R2-2a..c, R2-3..7, R3-1..4) in Response + 60 refs (55 confirmed, 5 closed-access marked unconfirmed) in Ref Table`: missing_ids=[], ref_rows=60
- **PASS** `R1-11 DOIs ([59] & [60]) and GitHub URL (https://github.com/Mythili23Manivel/Q1-JOURNAL) cited in Manuscript & Response`: Verified [59], [60] & GitHub URL
- **PASS** `Zero imprecise '91.50%' Neutral AUC claims & exact 5-seed Neutral AUCs (84.41/84.44/80.08/79.96) in MS & Resp`: Checked exact Drugs.com & WebMD Neutral OVR ROC-AUC
- **PASS** `Corrected Ref [7] DOI (10.11591/ijece.v14i3.pp3382-3393) & zero 404 DOI (pp2074-2082)`: Verified real Crossref DOI for Ref [7]

## Programmatic Numeric Verification Across Manuscript, Response & Cover Letter

- **PASS** Drugs.com DistilBERT macro_f1 (69.95 ± 0.74) in MS
- **PASS** Drugs.com DistilBERT accuracy (80.05 ± 0.36) in MS
- **PASS** Drugs.com BERT macro_f1 (70.75 ± 0.55) in MS
- **PASS** Drugs.com BERT accuracy (80.88 ± 0.18) in MS
- **PASS** Drugs.com PubMedBERT macro_f1 (70.79 ± 0.58) in MS
- **PASS** Drugs.com PubMedBERT accuracy (80.66 ± 0.13) in MS
- **PASS** Drugs.com RoBERTa macro_f1 (72.73 ± 0.72) in MS
- **PASS** Drugs.com RoBERTa accuracy (82.04 ± 0.30) in MS
- **PASS** Drugs.com E0 macro_f1 (73.82 ± 0.62) in MS
- **PASS** Drugs.com E0 accuracy (82.89 ± 0.35) in MS
- **PASS** Drugs.com E0 weighted_f1 (82.70 ± 0.29) in MS
- **PASS** Drugs.com ScalarMix macro_f1 (73.64 ± 0.41) in MS
- **PASS** Drugs.com ScalarMix accuracy (82.67 ± 0.22) in MS
- **PASS** Drugs.com E4-FL macro_f1 (73.72 ± 0.81) in MS
- **PASS** Drugs.com E4-FL accuracy (82.55 ± 0.32) in MS
- **PASS** Drugs.com E3 macro_f1 (73.78 ± 0.49) in MS
- **PASS** Drugs.com E3 accuracy (82.76 ± 0.22) in MS
- **PASS** Drugs.com E4_plain_CE macro_f1 (73.79 ± 0.65) in MS
- **PASS** Drugs.com E4_plain_CE accuracy (82.89 ± 0.21) in MS
- **PASS** Drugs.com E4 macro_f1 (73.75 ± 0.60) in MS
- **PASS** Drugs.com E4 accuracy (82.82 ± 0.18) in MS
- **PASS** Drugs.com E4 weighted_f1 (82.66 ± 0.25) in MS
- **PASS** WebMD E0 macro_f1 (69.29 ± 0.66) in MS
- **PASS** WebMD E0 accuracy (76.84 ± 1.14) in MS
- **PASS** WebMD E0 weighted_f1 (78.08 ± 0.73) in MS
- **PASS** WebMD E4 macro_f1 (69.17 ± 0.47) in MS
- **PASS** WebMD E4 accuracy (76.75 ± 0.72) in MS
- **PASS** WebMD E4 weighted_f1 (77.96 ± 0.55) in MS
- **PASS** E0 MF1 in Cover & MS
- **PASS** E4 MF1 in Cover & MS
- **PASS** WebMD E0 MF1 in Resp
- **PASS** WebMD E4 MF1 in Resp
- **PASS** Seed-42 E0/E4 discordant counts (627/609) in MS & Resp
- **PASS** E4_CW_only / E4_LS_only seed-42 MF1 in MS & Resp
- **PASS** Exact token '183,833,859' in MS
- **PASS** Exact token '188,863,498' in MS
- **PASS** Exact token '109,484,547' in MS
- **PASS** Exact token '183,833,872' in MS
- **PASS** Exact token '248,383' in MS
- **PASS** Exact token '560' in MS
- **PASS** Exact token '82.94' in MS
- **PASS** Exact token '82.30' in MS

Audited `158` manuscript paragraphs (`9` tables), `3` response tables (`16,997` chars in `RESPONSE_TO_REVIEWERS.docx`), `COVER_LETTER_TO_EDITOR.docx` (`3,137` chars), and `REFERENCE_VERIFICATION_TABLE.md` (`60` refs).