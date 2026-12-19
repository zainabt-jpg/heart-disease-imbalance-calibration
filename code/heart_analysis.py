"""Summarise heart_experiments.py output into tables and figures.

Usage:
    python heart_analysis.py <results_dir> <figure_style_dir> <out_dir>
"""
import sys, os
import numpy as np
import pandas as pd
from scipy import stats

res_dir, style_dir, out_dir = sys.argv[1], sys.argv[2], sys.argv[3]
sys.path.insert(0, style_dir)
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker
from figure_style import apply_style, PALETTE, MARKERS, save_figure, double_column, single_column, panel_label

os.makedirs(out_dir, exist_ok=True)
d = pd.read_csv(os.path.join(res_dir, "results_per_fold.csv"))
preds = pd.read_csv(os.path.join(res_dir, "predictions.csv.gz"))
desc = pd.read_csv(os.path.join(res_dir, "data_description.csv"))

MODELS = ["LR", "RF", "XGB", "LGBM"]
MODEL_NAMES = {"LR": "Logistic regression", "RF": "Random forest", "XGB": "XGBoost", "LGBM": "LightGBM"}
STRATS = ["none", "threshold_moving", "class_weight", "ros", "rus", "smote", "adasyn"]
STRAT_NAMES = {"none": "No correction", "threshold_moving": "Threshold moving", "class_weight": "Class weights",
               "ros": "Random oversampling", "rus": "Random undersampling", "smote": "SMOTE",
               "adasyn": "ADASYN"}
METRICS = ["auc", "pr_auc", "brier", "cal_intercept", "cal_slope", "sensitivity", "specificity",
           "precision", "f1", "accuracy"]
CENTRE_NAMES = {"cleveland": "Cleveland", "hungarian": "Hungarian", "switzerland": "Switzerland", "va": "VA Long Beach"}


def mean_ci(x, test_train_ratio=0.25):
    """Mean over repeated-CV folds with a 95% CI that uses the Nadeau-Bengio
    variance correction for overlapping training sets."""
    x = np.asarray(x, float); x = x[~np.isnan(x)]
    m = x.mean()
    if len(x) < 2:
        return m, np.nan, np.nan
    se = np.sqrt((1 / len(x) + test_train_ratio) * x.var(ddof=1))
    h = stats.t.ppf(0.975, len(x) - 1) * se
    return m, m - h, m + h


def corrected_paired(diff, test_train_ratio=0.25):
    """Nadeau-Bengio corrected resampled t-test for repeated k-fold CV differences.
    Returns mean, 95% CI and p-value with the variance inflated for overlapping training sets."""
    diff = np.asarray(diff, float); diff = diff[~np.isnan(diff)]
    J = len(diff); m = diff.mean(); s2 = diff.var(ddof=1)
    if s2 == 0:
        return m, m, m, 1.0
    se = np.sqrt((1 / J + test_train_ratio) * s2)
    t = m / se
    p = 2 * stats.t.sf(abs(t), J - 1)
    h = stats.t.ppf(0.975, J - 1) * se
    return m, m - h, m + h, p


def fmt(m, lo, hi, nd=3):
    if np.isnan(lo):
        return f"{m:.{nd}f}"
    return f"{m:.{nd}f} ({lo:.{nd}f} to {hi:.{nd}f})"


# ---------- Table 1: data description ----------
t1 = desc.copy()
t1["centre"] = t1.centre.map(CENTRE_NAMES)
keep = ["centre", "n", "disease", "prevalence"] + [c for c in t1.columns if c.startswith("missing_")]
t1 = t1[keep]
t1.to_csv(os.path.join(out_dir, "table1_data_description.csv"), index=False)

# ---------- CV tables (pooled, cleveland, pooled_reduced) ----------
def cv_table(design):
    x = d[d.design == design]
    rows = []
    for m in MODELS:
        for s in STRATS:
            g = x[(x.model == m) & (x.strategy == s)]
            if g.empty:
                continue
            r = {"model": MODEL_NAMES[m], "strategy": STRAT_NAMES[s], "folds": len(g)}
            for k in METRICS:
                r[k] = fmt(*mean_ci(g[k]))
            rows.append(r)
    return pd.DataFrame(rows)

for design, name in [("pooled", "table2_pooled_cv"), ("cleveland", "table3_cleveland_cv"),
                     ("pooled_reduced", "tableS1_pooled_reduced_cv")]:
    cv_table(design).to_csv(os.path.join(out_dir, f"{name}.csv"), index=False)

# Paired differences versus no correction (same folds), with the Nadeau-Bengio correction
def paired_diff(design):
    x = d[d.design == design]
    rows = []
    for m in MODELS:
        base = x[(x.model == m) & (x.strategy == "none")].set_index(["rep", "fold"])
        for s in STRATS[1:]:
            g = x[(x.model == m) & (x.strategy == s)].set_index(["rep", "fold"])
            r = {"model": m, "strategy": s}
            for k in ["auc", "brier", "cal_intercept", "cal_slope", "sensitivity", "specificity", "f1"]:
                diff = (g[k] - base.loc[g.index, k]).values
                mm, lo, hi, p = corrected_paired(diff)
                r.update({f"d_{k}": mm, f"d_{k}_lo": lo, f"d_{k}_hi": hi, f"p_{k}": p})
            rows.append(r)
    return pd.DataFrame(rows)

pdiff = paired_diff("pooled")
pdiff.to_csv(os.path.join(out_dir, "tableS2_pooled_paired_differences_vs_none.csv"), index=False)
cdiff = paired_diff("cleveland")
cdiff.to_csv(os.path.join(out_dir, "tableS3_cleveland_paired_differences_vs_none.csv"), index=False)

# ---------- LOCO table ----------
def loco_table(design):
    x = d[d.design == design]
    rows = []
    for c in CENTRE_NAMES:
        for m in MODELS:
            for s in STRATS:
                g = x[(x.test_centre == c) & (x.model == m) & (x.strategy == s)]
                if g.empty:
                    continue
                r = {"test_centre": CENTRE_NAMES[c], "model": MODEL_NAMES[m], "strategy": STRAT_NAMES[s]}
                for k in METRICS + ["mean_pred", "obs_rate"]:
                    r[k] = round(float(g[k].iloc[0]), 3)
                rows.append(r)
    return pd.DataFrame(rows)

loco_table("loco").to_csv(os.path.join(out_dir, "table4_leave_one_centre_out.csv"), index=False)
loco_table("loco_reduced").to_csv(os.path.join(out_dir, "tableS4_leave_one_centre_out_reduced.csv"), index=False)

# ---------- Leakage table ----------
rows = []
for m in MODELS:
    ok = d[(d.design == "cleveland") & (d.model == m) & (d.strategy == "smote")]
    lk = d[(d.design == "cleveland_leaky_smote") & (d.model == m)]
    r = {"model": MODEL_NAMES[m]}
    for k in ["auc", "accuracy", "f1", "sensitivity", "specificity"]:
        r[f"{k}_inside_folds"] = fmt(*mean_ci(ok[k]))
        r[f"{k}_before_split"] = fmt(*mean_ci(lk[k]))
    rows.append(r)
pd.DataFrame(rows).to_csv(os.path.join(out_dir, "table5_leakage_smote_before_split.csv"), index=False)

# ================= Figures =================
apply_style()
smodel_colors = {m: PALETTE[i] for i, m in enumerate(MODELS)}

# Figure 1: paired change vs none (pooled), three panels
fig, axes = plt.subplots(1, 3, figsize=double_column(aspect=0.42), sharey=True)
order = STRATS[1:]
for ax, (k, lab) in zip(axes, [("auc", "Change in AUC"), ("brier", "Change in Brier score"),
                               ("cal_intercept", "Change in calibration intercept")]):
    for j, m in enumerate(MODELS):
        sub = pdiff[pdiff.model == m].set_index("strategy").loc[order]
        y = np.arange(len(order)) + (j - 1.5) * 0.17
        ax.errorbar(sub[f"d_{k}"], y, xerr=[sub[f"d_{k}"] - sub[f"d_{k}_lo"], sub[f"d_{k}_hi"] - sub[f"d_{k}"]],
                    fmt=MARKERS[j], color=smodel_colors[m], ms=3.5, lw=0.8, capsize=0,
                    label=MODEL_NAMES[m])
    ax.axvline(0, color="0.4", lw=0.8, ls="--")
    ax.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(4))
    ax.set_xlabel(lab)
    ax.grid(axis="x", alpha=0.3)
axes[0].set_yticks(range(len(order)))
axes[0].set_yticklabels([STRAT_NAMES[s] for s in order])
axes[0].invert_yaxis()
for ax, l in zip(axes, "abc"):
    panel_label(ax, f"({l})")
fig.legend(*axes[0].get_legend_handles_labels(), loc="upper center", ncol=4, frameon=False,
           bbox_to_anchor=(0.5, 1.03))
fig.tight_layout(rect=(0, 0, 1, 0.92))
save_figure(fig, os.path.join(out_dir, "fig1_pooled_change_vs_none"))
plt.close(fig)

# Figure 2: LOCO AUC and calibration intercept by external centre
lo = d[d.design == "loco"]
fig, axes = plt.subplots(1, 2, figsize=double_column(aspect=0.42))
centres = list(CENTRE_NAMES)
show = ["none", "class_weight", "rus", "smote", "adasyn"]
for ax, (k, lab) in zip(axes, [("auc", "AUC, held-out centre"),
                               ("cal_intercept", "Calibration intercept, held-out centre")]):
    for j, s in enumerate(show):
        vals = [lo[(lo.test_centre == c) & (lo.strategy == s)][k].mean() for c in centres]
        x = np.arange(len(centres)) + (j - 2) * 0.13
        ax.scatter(x, vals, color=PALETTE[j], marker=MARKERS[j], s=18, label=STRAT_NAMES[s], zorder=3)
        # individual models as faint points
        for c_i, c in enumerate(centres):
            mv = lo[(lo.test_centre == c) & (lo.strategy == s)][k].values
            ax.scatter(np.full(len(mv), x[c_i]), mv, color=PALETTE[j], s=4, alpha=0.35, zorder=2)
    ax.set_xticks(range(len(centres)))
    ax.set_xticklabels([CENTRE_NAMES[c].replace(" ", "\n") for c in centres])
    ax.set_ylabel(lab)
    ax.grid(axis="y", alpha=0.3)
axes[1].axhline(0, color="0.4", lw=0.8, ls="--")
for ax, l in zip(axes, "ab"):
    ax.set_title(f"({l})", loc="left", fontweight="bold")
fig.legend(*axes[0].get_legend_handles_labels(), loc="upper center", ncol=5, frameon=False,
           bbox_to_anchor=(0.5, 1.03))
fig.tight_layout(rect=(0, 0, 1, 0.9), w_pad=3)
save_figure(fig, os.path.join(out_dir, "fig2_leave_one_centre_out"))
plt.close(fig)

# Figure 3: calibration curves (pooled CV, first repeat, out-of-fold) for each model
def cal_curve(y, p, bins=10):
    q = np.quantile(p, np.linspace(0, 1, bins + 1))
    q[0], q[-1] = -1, 2
    idx = np.digitize(p, q[1:-1])
    xs, ys = [], []
    for b in range(bins):
        mask = idx == b
        if mask.sum() > 0:
            xs.append(p[mask].mean()); ys.append(y[mask].mean())
    return np.array(xs), np.array(ys)

pp = preds[(preds.design == "pooled") & (preds.rep == 0)]
fig, axes = plt.subplots(1, 4, figsize=double_column(aspect=0.3), sharey=True)
for ax, m in zip(axes, MODELS):
    for j, s in enumerate(["none", "rus", "smote"]):
        g = pp[(pp.model == m) & (pp.strategy == s)]
        xs, ys = cal_curve(g.y.values, g.p.values)
        ax.plot(xs, ys, marker=MARKERS[j], ms=3, lw=1, color=PALETTE[j], label=STRAT_NAMES[s])
    ax.plot([0, 1], [0, 1], color="0.5", lw=0.8, ls="--")
    ax.set_xlim(0, 1); ax.set_ylim(0, 1)
    ax.set_title(MODEL_NAMES[m])
    ax.set_xlabel("Predicted probability")
axes[0].set_ylabel("Observed proportion")
fig.legend(*axes[0].get_legend_handles_labels(), loc="upper center", ncol=3, frameon=False,
           bbox_to_anchor=(0.5, 1.06))
fig.tight_layout(rect=(0, 0, 1, 0.9))
save_figure(fig, os.path.join(out_dir, "fig3_calibration_curves_pooled"))
plt.close(fig)

# Figure 4: decision curves (pooled, first repeat, out-of-fold), XGBoost and LR
ths = np.linspace(0.05, 0.8, 76)
def nb(y, p, t):
    n = len(y); pred = p >= t
    return (np.sum(pred & (y == 1)) - np.sum(pred & (y == 0)) * t / (1 - t)) / n
fig, axes = plt.subplots(1, 2, figsize=double_column(aspect=0.38), sharey=True)
for ax, m in zip(axes, ["LR", "XGB"]):
    g0 = pp[(pp.model == m) & (pp.strategy == "none")]
    y = g0.y.values
    ax.plot(ths, [nb(y, np.ones_like(y, float), t) for t in ths], color="0.6", lw=0.8, label="Treat all")
    ax.axhline(0, color="0.3", lw=0.8, label="Treat none")
    for j, s in enumerate(["none", "rus", "smote"]):
        g = pp[(pp.model == m) & (pp.strategy == s)]
        ax.plot(ths, [nb(g.y.values, g.p.values, t) for t in ths], color=PALETTE[j], lw=1.2,
                label=STRAT_NAMES[s])
    ax.set_ylim(-0.05, 0.6)
    ax.set_title(MODEL_NAMES[m])
    ax.set_xlabel("Threshold probability")
axes[0].set_ylabel("Net benefit")
fig.legend(*axes[0].get_legend_handles_labels(), loc="upper center", ncol=5, frameon=False,
           bbox_to_anchor=(0.5, 1.05))
fig.tight_layout(rect=(0, 0, 1, 0.9))
save_figure(fig, os.path.join(out_dir, "fig4_decision_curves_pooled"))
plt.close(fig)

# Figure 5: leakage inflation on Cleveland
fig, ax = plt.subplots(figsize=single_column(aspect=0.7))
for i, m in enumerate(MODELS):
    ok = d[(d.design == "cleveland") & (d.model == m) & (d.strategy == "smote")]["auc"]
    lk = d[(d.design == "cleveland_leaky_smote") & (d.model == m)]["auc"]
    a, alo, ahi = mean_ci(ok); b, blo, bhi = mean_ci(lk)
    ax.plot([a, b], [i, i], color="0.75", lw=1.5, zorder=1)
    ax.errorbar(a, i, xerr=[[a - alo], [ahi - a]], fmt="o", color=PALETTE[0], ms=4,
                label="SMOTE inside training folds" if i == 0 else None)
    ax.errorbar(b, i, xerr=[[b - blo], [bhi - b]], fmt="s", color=PALETTE[1], ms=4,
                label="SMOTE before the split" if i == 0 else None)
ax.set_yticks(range(len(MODELS)))
ax.set_yticklabels([MODEL_NAMES[m] for m in MODELS])
ax.set_xlabel("AUC, Cleveland, repeated 5-fold CV")
ax.grid(axis="x", alpha=0.3)
ax.legend(loc="upper center", bbox_to_anchor=(0.5, 1.25), ncol=1, frameon=False)
fig.tight_layout()
save_figure(fig, os.path.join(out_dir, "fig5_leakage_cleveland"))
plt.close(fig)
print("written to", out_dir)
