"""SHAP feature-importance stability across centres (XGBoost, no imbalance correction
and SMOTE). A model is fitted on each centre separately and on the pooled data;
mean |SHAP| is summed back to the 13 original variables and the rankings compared
with Kendall's tau.

Usage: python heart_shap_stability.py <data_dir> <figure_style_dir> <out_dir>
"""
import sys, os, itertools
import numpy as np
import pandas as pd
import shap
from scipy.stats import kendalltau
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from heart_experiments import load, preprocessor, COLS, CENTRES, SEED, SafeADASYN  # noqa
from imblearn.over_sampling import SMOTE
from xgboost import XGBClassifier

data_dir, style_dir, out_dir = sys.argv[1:4]
sys.path.insert(0, style_dir)
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from figure_style import apply_style, PALETTE, save_figure, double_column

os.makedirs(out_dir, exist_ok=True)
df = load(data_dir)
features = [c for c in COLS if c != "num"]
NAMES = {"cleveland": "Cleveland", "hungarian": "Hungarian", "switzerland": "Switzerland",
         "va": "VA Long Beach", "pooled": "Pooled"}


def importance(sub, smote=False):
    pre = preprocessor(features)
    X = pre.fit_transform(sub[features]); y = sub.y.values
    names = pre.get_feature_names_out()
    if smote:
        X, y = SMOTE(random_state=SEED, k_neighbors=min(5, min(np.bincount(y)) - 1)).fit_resample(X, y)
    clf = XGBClassifier(n_estimators=200, learning_rate=0.05, max_depth=3, subsample=0.8,
                        colsample_bytree=0.8, random_state=SEED, n_jobs=4, eval_metric="logloss")
    clf.fit(X, y)
    sv = shap.TreeExplainer(clf).shap_values(X)
    imp = np.abs(sv).mean(0)
    out = {}
    for n, v in zip(names, imp):
        base = n.split("__", 1)[1]
        orig = next(f for f in features if base == f or base.startswith(f + "_")
                    or base == f"missingindicator_{f}")
        out[orig] = out.get(orig, 0) + v
    return pd.Series(out).reindex(features).fillna(0)


rows = {}
for smote in [False, True]:
    tag = "smote" if smote else "none"
    for c in CENTRES + ["pooled"]:
        sub = df if c == "pooled" else df[df.centre == c]
        rows[(tag, c)] = importance(sub, smote)
imp = pd.DataFrame(rows)
imp.to_csv(os.path.join(out_dir, "tableS5_shap_importance_by_centre.csv"))

tau_rows = []
for tag in ["none", "smote"]:
    for a, b in itertools.combinations(CENTRES, 2):
        t = kendalltau(imp[(tag, a)], imp[(tag, b)]).statistic
        tau_rows.append(dict(strategy=tag, centre_a=NAMES[a], centre_b=NAMES[b], kendall_tau=round(t, 3)))
    for c in CENTRES + ["pooled"]:
        pass
for c in CENTRES + ["pooled"]:
    t = kendalltau(imp[("none", c)], imp[("smote", c)]).statistic
    tau_rows.append(dict(strategy="none_vs_smote", centre_a=NAMES[c], centre_b=NAMES[c], kendall_tau=round(t, 3)))
pd.DataFrame(tau_rows).to_csv(os.path.join(out_dir, "tableS6_shap_rank_agreement.csv"), index=False)

# Figure: heatmap of importance ranks per centre (no correction)
apply_style()
LABELS = {"cp": "Chest pain type", "chol": "Cholesterol", "ca": "Major vessels (ca)", "thal": "Thallium (thal)",
          "slope": "ST slope", "oldpeak": "ST depression", "exang": "Exercise angina", "sex": "Sex",
          "age": "Age", "thalach": "Max heart rate", "trestbps": "Resting BP", "fbs": "Fasting glucose",
          "restecg": "Resting ECG"}
ranks = imp.xs("none", axis=1, level=0).rank(ascending=False, method="min")
order = ranks["pooled"].sort_values().index
cols = CENTRES + ["pooled"]
R = ranks.loc[order, cols].values
fig, ax = plt.subplots(figsize=double_column(width_mm=120, aspect=0.75))
im = ax.imshow(R, cmap="viridis_r", vmin=1, vmax=len(features), aspect="auto")
for i in range(R.shape[0]):
    for j in range(R.shape[1]):
        ax.text(j, i, f"{int(R[i, j])}", ha="center", va="center", fontsize=7,
                color="black" if R[i, j] <= 6 else "white")
ax.set_xticks(range(len(cols))); ax.set_xticklabels([NAMES[c].replace(" ", "\n", 1) if c == "va" else NAMES[c] for c in cols])
ax.set_yticks(range(len(order))); ax.set_yticklabels([LABELS[f] for f in order])
ax.tick_params(length=0)
for sp in ax.spines.values():
    sp.set_visible(False)
cb = fig.colorbar(im, ax=ax, fraction=0.04, pad=0.02)
cb.set_label("Rank of mean |SHAP| (1 = most important)")
cb.ax.invert_yaxis()
fig.tight_layout()
save_figure(fig, os.path.join(out_dir, "fig6_shap_rank_by_centre"))
print(pd.DataFrame(tau_rows).to_string())
