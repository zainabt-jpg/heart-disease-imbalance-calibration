# Pre-specified plan 4: does a sensitivity-targeted threshold survive transport, and how many local cases restore it? (written 2026-12-28 09:55 UTC, before running)

Target: sensitivity 0.90. Home threshold t_home = threshold giving 90% sensitivity on the training data (out-of-fold not needed for LR; in-sample on training cases).
Models: L2 logistic regression only (pre-fixed, to keep it simple and identical across datasets).
Sites:
  A. UCI, leave-one-centre-out (4 centres; Switzerland has only 8 non-diseased, kept).
  B. BRFSS 2023 -> BRFSS 2021, model trained on all of BRFSS 2023 (11 NHANES-harmonisable predictors, as in plan 3), each 2021 state a site.
  C. BRFSS 2023 -> NHANES 2017-2020 (one site).
Methods:
  T0 keep t_home.
  T1 local threshold: take a random local sample containing k diseased patients (k in {10, 20, 50}), set threshold = the score below which 10% of those local cases fall (empirical 10th percentile); evaluate on remaining patients.
  Draws: 200 per UCI centre and NHANES, 50 per BRFSS state. If a site has fewer than k+10 cases, that k is skipped for it.
Outcomes: realised sensitivity and specificity on held-out patients of the site.
"Acceptable" = realised sensitivity within 0.85-0.95.
Success (fixed now):
  S1 failure exists: T0 sensitivity outside 0.85-0.95 in at least one UCI centre (else the question is moot there).
  S2 restore: at some k, T1's median sensitivity is acceptable in >= 75% of all sites (A, B and C pooled, each site counted once) AND, among sites where T0 is not acceptable, T1's median sensitivity is acceptable in >= 75% of them.
  S3 reliability: at that k, the share of draws with acceptable sensitivity under T1 is >= 70% averaged over sites.
  Recommend "re-set the threshold with k local cases" at the smallest k meeting S2 and S3. Otherwise report as not recommended.
Specificity change vs T0 is reported, not a criterion.

# Results (2026-12-28)
55 sites (4 UCI centres, 50 BRFSS 2021 states, NHANES).
T0 (home threshold targeting 90% sensitivity): acceptable (0.85-0.95) in 87% of sites. UCI: Cleveland 0.62, Hungarian 0.84, Switzerland 0.86, VA 0.89. BRFSS 2021 median 0.89 (0.83-0.95; 90% acceptable). NHANES 0.90.
S1 met (Cleveland and Hungarian outside the band).
k=10: median-acceptable 29% of sites -> fails S2.
k=20: median-acceptable 100% (100% of the 7 T0-failed sites) -> S2 met; draw reliability 53% -> S3 fails.
k=50: median-acceptable 100% (100% of T0-failed) -> S2 met; draw reliability 72% -> S3 met. Median sensitivity 0.89; median specificity change -0.004.
RECOMMENDED under the pre-specified rule: re-set the threshold from 50 local diseased patients. Cleveland: 0.62 -> 0.90.
Caveat: per-site draw reliability at k=50 was 55-68% in the UCI centres (the 72% average is carried by BRFSS states); with 50 cases a single hospital's realised sensitivity still varies by draw.
