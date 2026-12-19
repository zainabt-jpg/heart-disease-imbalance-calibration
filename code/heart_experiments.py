"""Leakage-free, multi-centre evaluation of class-imbalance correction for
heart disease prediction on the four UCI Heart Disease centres.

Usage:
    python heart_experiments.py <data_dir> <out_dir> [--quick]

<data_dir> holds processed.{cleveland,hungarian,switzerland,va}.data files
(named cleveland.data, hungarian.data, switzerland.data, va.data).

Every preprocessing step (imputation, encoding, scaling, resampling) is fitted
inside the training fold only. Hyperparameters are tuned in an inner CV on the
training fold with log loss (a proper scoring rule).
"""
import sys, os, json, warnings, time
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.model_selection import StratifiedKFold, GridSearchCV
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline as SkPipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score, average_precision_score, brier_score_loss, log_loss
from imblearn.pipeline import Pipeline
from imblearn.over_sampling import SMOTE, ADASYN, RandomOverSampler
from imblearn.under_sampling import RandomUnderSampler
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier

warnings.filterwarnings("ignore")
SEED = 2026
COLS = ["age", "sex", "cp", "trestbps", "chol", "fbs", "restecg", "thalach",
        "exang", "oldpeak", "slope", "ca", "thal", "num"]
CENTRES = ["cleveland", "hungarian", "switzerland", "va"]
NUM = ["age", "trestbps", "chol", "thalach", "oldpeak", "ca"]
BIN = ["sex", "fbs", "exang"]
CAT = ["cp", "restecg", "slope", "thal"]
REDUCED_DROP = ["ca", "thal", "slope"]
STRATEGIES = ["none", "class_weight", "ros", "rus", "smote", "adasyn"]
MODELS = ["LR", "RF", "XGB", "LGBM"]
DCA_THRESHOLDS = [0.1, 0.2, 0.3, 0.4, 0.5]


class SafeADASYN(ADASYN):
    """ADASYN raises an error when a training fold is so close to balanced that
    it would generate no samples. In that case the fold is left unchanged and
    the event is counted, so it can be reported."""
    fallback_count = 0

    def _fit_resample(self, X, y):
        try:
            return super()._fit_resample(X, y)
        except ValueError:
            SafeADASYN.fallback_count += 1
            return X, y


def load(data_dir):
    frames = []
    for c in CENTRES:
        rows = []
        for line in open(os.path.join(data_dir, f"{c}.data")):
            parts = line.strip().split(",")
            if len(parts) != 14:
                continue
            try:
                float(parts[0])
            except ValueError:
                continue  # header row in some copies
            rows.append([np.nan if p == "?" else float(p) for p in parts])
        df = pd.DataFrame(rows, columns=COLS)
        df["centre"] = c
        frames.append(df)
    df = pd.concat(frames, ignore_index=True)
    # Physiologically impossible zeros are missing values in this dataset.
    df.loc[df.chol == 0, "chol"] = np.nan
    df.loc[df.trestbps == 0, "trestbps"] = np.nan
    df["y"] = (df.num > 0).astype(int)
    return df


def preprocessor(features):
    num = [f for f in NUM if f in features]
    binr = [f for f in BIN if f in features]
    cat = [f for f in CAT if f in features]
    return ColumnTransformer([
        ("num", SkPipeline([("imp", SimpleImputer(strategy="median", add_indicator=True)),
                            ("sc", StandardScaler())]), num),
        ("bin", SimpleImputer(strategy="most_frequent"), binr),
        ("cat", SkPipeline([("imp", SimpleImputer(strategy="constant", fill_value=-1)),
                            ("oh", OneHotEncoder(handle_unknown="ignore"))]), cat),
    ])


def make_pipeline(model, strategy, features, y_train):
    cw = strategy == "class_weight"
    pos_w = (y_train == 0).sum() / max((y_train == 1).sum(), 1)
    if model == "LR":
        clf = LogisticRegression(max_iter=2000, class_weight="balanced" if cw else None)
        grid = {"clf__C": [0.01, 0.1, 1, 10]}
    elif model == "RF":
        clf = RandomForestClassifier(n_estimators=200, random_state=SEED, n_jobs=1,
                                     class_weight="balanced" if cw else None)
        grid = {"clf__min_samples_leaf": [1, 5, 10]}
    elif model == "XGB":
        clf = XGBClassifier(n_estimators=200, learning_rate=0.05, subsample=0.8,
                            colsample_bytree=0.8, random_state=SEED, n_jobs=1,
                            eval_metric="logloss", scale_pos_weight=pos_w if cw else 1.0)
        grid = {"clf__max_depth": [2, 4]}
    elif model == "LGBM":
        clf = LGBMClassifier(n_estimators=200, learning_rate=0.05, subsample=0.8,
                             subsample_freq=1, colsample_bytree=0.8, random_state=SEED,
                             n_jobs=1, verbose=-1, class_weight="balanced" if cw else None)
        grid = {"clf__num_leaves": [7, 15]}
    steps = [("pre", preprocessor(features))]
    sampler = {"ros": RandomOverSampler(random_state=SEED),
               "rus": RandomUnderSampler(random_state=SEED),
               "smote": SMOTE(random_state=SEED),
               "adasyn": SafeADASYN(random_state=SEED)}.get(strategy)
    if sampler is not None:
        steps.append(("samp", sampler))
    steps.append(("clf", clf))
    return Pipeline(steps), grid


def calibration_slope_intercept(y, p):
    """Logistic recalibration: logit(P(y)) = a + b*logit(p).
    Returns (calibration-in-the-large with slope fixed at 1, slope)."""
    p = np.clip(p, 1e-6, 1 - 1e-6)
    lp = np.log(p / (1 - p))
    # slope (and joint intercept) by Newton-Raphson, unpenalised
    X = np.column_stack([np.ones_like(lp), lp])
    beta = np.zeros(2)
    for _ in range(50):
        mu = 1 / (1 + np.exp(-X @ beta))
        W = mu * (1 - mu)
        H = X.T @ (X * W[:, None]) + 1e-9 * np.eye(2)
        step = np.linalg.solve(H, X.T @ (y - mu))
        beta += step
        if np.abs(step).max() < 1e-8:
            break
    slope = beta[1]
    # calibration-in-the-large: intercept with offset lp, slope fixed to 1
    a = 0.0
    for _ in range(50):
        mu = 1 / (1 + np.exp(-(a + lp)))
        step = (y - mu).sum() / max((mu * (1 - mu)).sum(), 1e-9)
        a += step
        if abs(step) < 1e-8:
            break
    return a, slope


def net_benefit(y, p, t):
    n = len(y)
    pred = p >= t
    tp = np.sum(pred & (y == 1)); fp = np.sum(pred & (y == 0))
    return tp / n - fp / n * t / (1 - t)


def metrics(y, p, threshold):
    out = {}
    out["auc"] = roc_auc_score(y, p) if len(np.unique(y)) > 1 else np.nan
    out["pr_auc"] = average_precision_score(y, p) if len(np.unique(y)) > 1 else np.nan
    out["brier"] = brier_score_loss(y, p)
    out["log_loss"] = log_loss(y, np.clip(p, 1e-6, 1 - 1e-6), labels=[0, 1])
    out["cal_intercept"], out["cal_slope"] = calibration_slope_intercept(y, p)
    out["mean_pred"] = float(np.mean(p)); out["obs_rate"] = float(np.mean(y))
    pred = (p >= threshold).astype(int)
    tp = np.sum((pred == 1) & (y == 1)); tn = np.sum((pred == 0) & (y == 0))
    fp = np.sum((pred == 1) & (y == 0)); fn = np.sum((pred == 0) & (y == 1))
    out["sensitivity"] = tp / max(tp + fn, 1)
    out["specificity"] = tn / max(tn + fp, 1)
    out["precision"] = tp / max(tp + fp, 1)
    out["f1"] = 2 * tp / max(2 * tp + fp + fn, 1)
    out["accuracy"] = (tp + tn) / len(y)
    for t in DCA_THRESHOLDS:
        out[f"nb_{t}"] = net_benefit(y, p, t)
        out[f"nb_all_{t}"] = net_benefit(y, np.ones_like(p), t)
    return out


def fit_predict(model, strategy, features, Xtr, ytr, Xte, inner_seed):
    pipe, grid = make_pipeline(model, strategy, features, ytr)
    inner = StratifiedKFold(n_splits=3, shuffle=True, random_state=inner_seed)
    gs = GridSearchCV(pipe, grid, scoring="neg_log_loss", cv=inner, n_jobs=1, refit=True)
    gs.fit(Xtr[features], ytr)
    return gs.predict_proba(Xte[features])[:, 1], gs.best_params_


def run_unit(design, model, strategy, features, tr_idx, te_idx, df, rep, fold, test_centre):
    Xtr, ytr = df.iloc[tr_idx], df.y.values[tr_idx]
    Xte, yte = df.iloc[te_idx], df.y.values[te_idx]
    p, best = fit_predict(model, strategy, features, Xtr, ytr, Xte, SEED + 100 * rep + fold)
    rows = []
    thresholds = {"0.5": 0.5}
    if strategy == "none":
        thresholds["train_prev"] = float(ytr.mean())  # threshold moving
    for tname, t in thresholds.items():
        r = dict(design=design, model=model, strategy=strategy if tname == "0.5" else "threshold_moving",
                 threshold=t, rep=rep, fold=fold, test_centre=test_centre,
                 n_train=len(tr_idx), n_test=len(te_idx), best_params=json.dumps(best))
        r.update(metrics(yte, p, t))
        rows.append(r)
    preds = pd.DataFrame(dict(design=design, model=model, strategy=strategy, rep=rep, fold=fold,
                              test_centre=test_centre, idx=te_idx, y=yte, p=p))
    return rows, preds


def leaky_unit(model, df_sub, features, rep, fold, tr_idx, te_idx):
    """Demonstrates the common error: SMOTE on the full dataset before the split."""
    pre = preprocessor(features)
    X = pre.fit_transform(df_sub[features])
    Xs, ys = SMOTE(random_state=SEED).fit_resample(X, df_sub.y.values)
    # split the oversampled data (synthetic points end up in both train and test)
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED + rep)
    tr, te = list(skf.split(Xs, ys))[fold]
    pipe, grid = make_pipeline(model, "none", features, ys[tr])
    clf = pipe.steps[-1][1]
    gs = GridSearchCV(SkPipeline([("clf", clf)]), grid, scoring="neg_log_loss",
                      cv=StratifiedKFold(3, shuffle=True, random_state=SEED), n_jobs=1)
    gs.fit(Xs[tr], ys[tr])
    p = gs.predict_proba(Xs[te])[:, 1]
    r = dict(design="cleveland_leaky_smote", model=model, strategy="smote_before_split",
             threshold=0.5, rep=rep, fold=fold, test_centre="cleveland",
             n_train=len(tr), n_test=len(te), best_params=json.dumps(gs.best_params_))
    r.update(metrics(ys[te], p, 0.5))
    return r


def main():
    data_dir, out_dir = sys.argv[1], sys.argv[2]
    quick = "--quick" in sys.argv
    reps = 1 if quick else 3
    os.makedirs(out_dir, exist_ok=True)
    df = load(data_dir)
    full = [c for c in COLS if c != "num"]
    reduced = [c for c in full if c not in REDUCED_DROP]

    # data description
    desc = df.groupby("centre").agg(n=("y", "size"), disease=("y", "sum"))
    desc["prevalence"] = desc.disease / desc.n
    for f in full:
        desc[f"missing_{f}"] = df.groupby("centre")[f].apply(lambda s: s.isna().mean())
    desc.to_csv(os.path.join(out_dir, "data_description.csv"))

    jobs = []
    # Design 1: pooled 4 centres, repeated stratified 5-fold (stratified by centre x outcome)
    strat = df.centre + "_" + df.y.astype(str)
    for feats, dname in [(full, "pooled"), (reduced, "pooled_reduced")]:
        for rep in range(reps):
            skf = StratifiedKFold(5, shuffle=True, random_state=SEED + rep)
            for fold, (tr, te) in enumerate(skf.split(df, strat)):
                for m in MODELS:
                    for s in STRATEGIES:
                        jobs.append((dname, m, s, feats, tr, te, rep, fold, "pooled"))
    # Design 2: Cleveland only (the setting used in most published papers)
    cle = np.where(df.centre == "cleveland")[0]
    for rep in range(reps):
        skf = StratifiedKFold(5, shuffle=True, random_state=SEED + rep)
        for fold, (tr, te) in enumerate(skf.split(cle, df.y.values[cle])):
            for m in MODELS:
                for s in STRATEGIES:
                    jobs.append(("cleveland", m, s, full, cle[tr], cle[te], rep, fold, "cleveland"))
    # Design 3: leave-one-centre-out (transportability)
    for feats, dname in [(full, "loco"), (reduced, "loco_reduced")]:
        for c in CENTRES:
            tr = np.where(df.centre != c)[0]; te = np.where(df.centre == c)[0]
            for m in MODELS:
                for s in STRATEGIES:
                    jobs.append((dname, m, s, feats, tr, te, 0, 0, c))

    print(f"{len(jobs)} evaluation units", flush=True)
    t0 = time.time()
    res = Parallel(n_jobs=-1, verbose=5)(delayed(run_unit)(*j[:5], j[5], df, *j[6:]) for j in jobs)
    rows = [r for rs, _ in res for r in rs]
    preds = pd.concat([p for _, p in res], ignore_index=True)

    # Leakage demonstration on Cleveland
    dfc = df.iloc[cle].reset_index(drop=True)
    leaky = Parallel(n_jobs=-1)(delayed(leaky_unit)(m, dfc, full, rep, fold, None, None)
                                for m in MODELS for rep in range(reps) for fold in range(5))
    rows += leaky
    print(f"done in {time.time() - t0:.0f}s", flush=True)

    pd.DataFrame(rows).to_csv(os.path.join(out_dir, "results_per_fold.csv"), index=False)
    preds.to_csv(os.path.join(out_dir, "predictions.csv.gz"), index=False, compression="gzip")


if __name__ == "__main__":
    main()
