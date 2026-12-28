# Class-imbalance correction in heart disease prediction

Code, data and results for the manuscript:

> Al-Ars ZT. *Adjust the Threshold, Not the Data: Class Imbalance and Transportability in Heart Disease Prediction.* (manuscript submitted for publication)

The study compares no correction, threshold moving, class weights, random over- and undersampling, SMOTE and ADASYN for logistic regression, random forest, XGBoost and LightGBM on the four centres of the UCI Heart Disease data (Cleveland, Hungarian, Switzerland, VA Long Beach; 920 patients). All preprocessing and resampling are fitted inside training folds, and hyperparameters are tuned in an inner cross-validation loop.

## Contents

| Path | What it is |
|---|---|
| `code/heart_experiments.py` | Runs every model, strategy and validation design (pooled CV, Cleveland CV, leave-one-centre-out, reduced feature set, SMOTE-before-split leakage demonstration). Writes per-fold results and out-of-fold predictions. |
| `code/heart_analysis.py` | Builds the tables and Figures 1-5 from the per-fold results, with Nadeau-Bengio corrected confidence intervals and tests. |
| `code/heart_shap_stability.py` | SHAP importance by centre and rank agreement (Kendall's tau); Figure 6. |
| `code/figure_style.py` | Shared plotting style (colour-blind-safe palette, 600 dpi export). |
| `data/` | Processed UCI Heart Disease files for the four centres (Janosi et al., 1989; doi:10.24432/C52P4X), licensed CC BY 4.0. |
| `results/` | Tables (CSV) and figures (PDF, SVG, PNG) as reported in the paper. |
| `results/raw/` | Per-fold metrics and out-of-fold predictions produced by `heart_experiments.py`. |
| `extension/` | Replication in BRFSS 2023 (420,580 US adults), prevalence adjustment, local updating, a "check, then update" rule tested on BRFSS 2021 and NHANES, and threshold transport, with pre-specified analysis plans. See `extension/README.md`. |

## Reproduce

Python 3.13 was used.

```bash
pip install -r requirements.txt
python code/heart_experiments.py data out/raw            # about 5 minutes on 4 cores
python code/heart_analysis.py out/raw code out           # tables and Figures 1-5
python code/heart_shap_stability.py data code out        # Tables S5-S6 and Figure 6
```

Add `--quick` to the first command for a one-repeat test run. The random seed is fixed at 2026.

## Figure numbers

File names follow the order in which the figures were produced. In the manuscript:

| Manuscript | File |
|---|---|
| Figure 1 | `fig1_pooled_change_vs_none` |
| Figure 2 | `fig3_calibration_curves_pooled` |
| Figure 3 | `fig4_decision_curves_pooled` |
| Figure 4 | `fig5_leakage_cleveland` |
| Figure 5 | `fig2_leave_one_centre_out` |
| Figure 6 | `fig6_shap_rank_by_centre` |

## Licence

Code: MIT. Data: CC BY 4.0, as distributed by the UCI Machine Learning Repository.
