# Pre-specified analysis plan (written 2026-12-28 08:50 UTC, before any model was fitted on BRFSS)

Data: CDC BRFSS 2023 (official LLCP2023.XPT), 50 US states + DC; territories excluded.
Outcome: ever told coronary heart disease/angina (CVDCRHD4=1) or myocardial infarction (CVDINFR4=1); "don't know/refused" excluded.
Predictors (15): age group, sex, BMI, high blood pressure, high cholesterol, diabetes, smoking status, physical activity, kidney disease, stroke, general health, income, education, depression, heavy drinking. Don't know/refused/missing -> own category.

Design: states randomly split (seed 2026) into 5 groups; leave-one-group-out. Models fitted on training states only; evaluated on every held-out state separately.
Models: L2 logistic regression; LightGBM (trained on a random 100,000-person subsample of the training states for compute).
Imbalance strategies: none, threshold moving, class weights, random undersampling, SMOTE (on the subsample).

Question A (replication): does any correction change held-out-state AUC by more than 0.01 vs none? Effect on calibration intercept/slope.
Question B (practical contribution): prior-shift recalibration on the uncorrected model:
  B1: logit p' = logit p + logit(pi_target) - logit(pi_train), with pi_target = observed state prevalence (oracle, as from public surveillance).
  B2: same, with pi_target estimated from unlabeled target data by the Saerens EM algorithm (no labels needed).
  Also applied to undersampled/class-weighted models to undo their shift.
Success rule (fixed now): a variant is claimed useful only if, on held-out states, it lowers |calibration-in-the-large| AND log loss vs the uncorrected model in at least 75% of states for both LR and LightGBM, with median log-loss improvement > 0. Otherwise reported as not useful.

# Results (run 2026-12-28, after the plan above)
n = 420,580 adults, 49 states (state prevalence 4.9%–13.2%), overall prevalence 8.5%.
A. No correction improved held-out-state AUC by >0.01 (median ΔAUC −0.010 to +0.0004; SMOTE+LightGBM slightly worse). Uncorrected models were well calibrated (median calibration intercept 0.015, slope ~1.00); class weights, undersampling and SMOTE (LR) shifted the intercept to about −2.4 (large overestimation of risk). Replicates the UCI finding at scale.
B. Prior-shift recalibration FAILED the pre-specified rule: oracle prevalence correction improved |CITL| and log loss in only 22–27% of states; EM-estimated in 4–6%. Interpretation: between-state prevalence differences are explained by case-mix (covariate shift), which the model already captures, so adjusting to local prevalence double-counts. Not claimed as a method; reported as a negative, practical finding.
Note: "undo_only" for class weights used the wrong reference prior (resampled-data mean); to be redone with 0.5 if used.
