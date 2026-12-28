# Pre-specified plan 2: local model updating with a small target sample (written 2026-12-28 08:55 UTC, before running)

Question: when a heart-disease model is moved to a new site, how many local patients are needed to make its risks trustworthy, and which simple update works?
Datasets: (1) UCI Heart Disease, leave-one-centre-out (4 centres); (2) CDC BRFSS 2023, leave-state-group-out (49 states), same models as plan 1.
Base models: uncorrected L2 logistic regression and LightGBM trained on the other sites.
Local sample sizes: UCI n_local in {25, 50, 100} (only if >= 40 target patients remain for testing); BRFSS n_local in {50, 100, 200, 500}.
For each target site and n_local: 200 random draws (seed 2026); the local sample is used only for updating; evaluation on the remaining target patients.
Update methods:
  U0 none; U1 intercept update (logistic recalibration with logit(p) as offset); U2 intercept+slope recalibration; U3 refit a new LR on the local sample only (penalised, C=1); U4 prevalence correction using local-sample prevalence.
Metrics: |calibration-in-the-large|, calibration slope, log loss, Brier, AUC.
Success rule (fixed now): a method is recommended at the smallest n_local where, for BOTH datasets and BOTH base models, its median (over draws) log loss is lower than U0 AND lower than U3 in >= 75% of target sites, and its median |CITL| is lower than U0's in >= 75% of target sites. If no method meets it, report that no simple update is reliable.

Amendment before running (08:58 UTC, for compute): BRFSS uses 50 draws per state and n_local instead of 200; UCI keeps 200.
Amendment 2 (before any BRFSS updating result was seen; first run timed out): per BRFSS state, evaluation uses at most 3,000 randomly chosen remaining residents; U3 fitted once per draw and shared across base models; run parallel by state group.

# Results (2026-12-28)
Pre-specified rule NOT met: no method passed on both datasets.
- UCI (referral hospitals; transported model badly calibrated, median |CITL| 0.80–0.98): intercept update (U1) with only 25 local patients cut |CITL| roughly in half (to 0.43–0.46) and beat no-update and local refit on log loss in 3 of 4 centres for both LR and LightGBM. Local refit lost AUC (0.74 vs 0.79–0.81).
- BRFSS (general population; transported model already well calibrated, median |CITL| ~0.07): every update with 50–500 local people made calibration and log loss WORSE in >=78% of states (sampling noise outweighs the small bias). Local refit lost much AUC (0.69–0.79 vs 0.845).
Interpretation (post hoc, to be tested before any claim): updating helps only when the transported model is clearly miscalibrated; a "check first, then update" rule is a candidate, needing a fresh pre-specified test, ideally on an independent dataset (e.g., BRFSS 2021).
