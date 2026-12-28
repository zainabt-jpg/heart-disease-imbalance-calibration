# Pre-specified plan 3: "check, then update" rule on unseen data (written 2026-12-28 09:30 UTC, before downloading BRFSS 2021 or NHANES)

Rule R (fixed): take n local patients; fit the intercept update a (logistic recalibration, logit(p) as offset) with its 95% Wald CI. If the CI excludes 0, apply the intercept update (U1); otherwise leave the model unchanged (U0).
Comparators: U0 (never update), U1 (always intercept-update).
Base model (fixed): L2 logistic regression trained on ALL of BRFSS 2023 using only predictors that can be harmonised with NHANES: age group, sex, BMI, high blood pressure, high cholesterol, diabetes, smoking status, kidney disease, stroke, general health, education. Outcome: ever CHD/angina or MI.
Unseen test data:
  T1 BRFSS 2021, each state as a site (temporal + geographic transfer). n in {25, 50, 100, 200}; 50 draws/state; evaluation on up to 3,000 remaining residents.
  T2 NHANES 2017–March 2020 pre-pandemic adults (different survey: in-person interview), one site. n in {25, 50, 100, 200}; 200 draws.
Main claim at n = 100.
Success (all fixed now):
  S1 non-harm: in T1, R's median log loss is not worse than U0 by more than 0.001 in >= 75% of states.
  S2 benefit: in T2, IF the base model's |CITL| on all of NHANES exceeds 0.20 ("transfer fails"), R must have lower log loss than U0 in >= 75% of draws. If |CITL| <= 0.20, the "correct it" half is untested and is reported as a limitation.
  R is recommended only if S1 holds and S2 holds (or is untested, stated as limitation). Also report R vs U1.

# Results (2026-12-28)
Base model on unseen data: NHANES 2017–2020 (n=9,180, prev 7.9%) AUC 0.864, full-sample CITL -0.117; BRFSS 2021 (n=427,067) state |CITL| median 0.076, max 0.369.
S1 (non-harm, BRFSS 2021, n=100): R not worse than U0 in 74% of states -> FAILS by 1 point (86% at n=25, 80% at n=50, 76% at n=200).
S2 (benefit, NHANES): |CITL| 0.117 <= 0.20 -> transfer did not fail, so the "correct it" half is UNTESTED on unseen data (limitation).
Secondary: R beat always-update (U1) in 65–85% of draws in both datasets; R applied the update in only 0–7% of draws.
Conclusion: rule R not recommended under the pre-specified criteria. Supported practical message: models built on general-population data transported well to new states, a new year and a different survey; small-sample local updating is mostly unnecessary there, and always-updating is worse than leaving the model alone.
