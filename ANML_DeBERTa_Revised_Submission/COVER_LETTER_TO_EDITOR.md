# Cover Letter to the Editor

Dear Editor-in-Chief and Associate Editor,

We are pleased to submit the revised version of our manuscript, now retitled “Learned-Weight Multi-Layer DeBERTa for Three-Class Drug Review Sentiment Classification: A Multi-Seed Empirical Study and Cross-Platform Evaluation,” for your consideration.

In direct response to the Editorial Office and Reviewers 1–3, we wish to make an explicit and transparent disclosure regarding a change in our headline experimental results. Our initial single-seed submission reported higher accuracy figures (including 89.66% for ANML-DeBERTa vs. 87.67% for DeBERTa-v3-base). During comprehensive verification and multi-seed re-execution, we discovered that the original training notebooks, Stage-2/LR scheduler configurations, logs, and checkpoints underlying those initial figures were absent from the project archive, and the earlier headline numbers could not be reproduced from scratch.

To uphold strict scientific integrity and reproducibility, we have excluded those unverified single-seed figures entirely and omitted revision history from the revised manuscript body. Every reported result in the manuscript now derives strictly from 67 controlled runs executed on NVIDIA A100 GPUs alongside saved per-sample predictions (archived publicly with all experiment code at https://github.com/Mythili23Manivel/Q1-JOURNAL): 50 five-seed Drugs.com runs across 10 configurations (seeds 42, 123, 2024, 2025, 3407), 7 exploratory seed-42 objective/layer ablations (reported descriptively without cross-seed significance claims), and 10 zero-shot external validation runs across 248,383 cleaned, conflict-free, non-overlapping WebMD reviews.

Across five seeds with Holm–Bonferroni multiple-comparison correction (m = 12) under the shared untuned 5e-6 constant-LR encoder protocol, DeBERTa-v3-base (E0: 73.82 ± 0.62% Macro F1, 82.89 ± 0.35% accuracy) outperformed DistilBERT (p_holm = 0.0079), BERT-base (p_holm = 0.0079), and PubMedBERT (p_holm = 0.0008), while its nominal difference over RoBERTa (unadjusted p = 0.0317 Macro F1, p = 0.0089 Acc) did not survive Holm correction (p_holm = 0.2857 / 0.0803). Crucially, even with a 3x higher head learning rate (1.5e-5 vs. 5e-6 for E0, disclosed explicitly in Methods and Limitations), global multi-layer ANML fusion (E4: 73.75 ± 0.60% Macro F1), 12-layer ScalarMix (73.64%), Final-Layer-Only E4-FL (73.72%), and mild CW/LS all exhibited no detectable difference relative to E0 on either Drugs.com or WebMD (without claiming formal statistical equivalence). We have reframed the entire manuscript—and reported that global gates stayed near initial values (possibly reflecting undertraining under the fixed 4-epoch schedule), unrun input-dependent gating due to compute limits, Neutral-class boundary forensics, and point-by-point responses to every reviewer comment—around these reproducible findings.

Thank you for your time, editorial guidance, and fair consideration of our revised study.

Sincerely,
V. Devisurya, Mythili M, Priyanka K, Nagaraj P, and Ayodeji Olalekan Salau* (Corresponding Author)
