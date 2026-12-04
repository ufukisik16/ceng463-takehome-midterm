"""Question 3 - Numerical regression, regularization and generalization (California Housing).

Protocol: own fixed 60/20/20 split of the housing data (seed 42, stratified on target deciles),
saved to data/splits/housing_splits.json. Every model is tuned with the SAME 5-fold KFold CV
(shuffled, seed 42) on the TRAINING partition; selection metric: RMSE. Tuned models are refitted on
the full training partition and evaluated on the validation partition. All imputation, scaling,
encoding and feature construction live inside sklearn Pipelines.

The housing TEST partition is not loaded unless the script is run with --final-test (one final,
post-freeze evaluation; never used for any choice made in this script).

Outputs (results/tables, results/figures), all prefixed q3_.
"""
import argparse
import json
import time
import warnings

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.compose import TransformedTargetRegressor
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import Lasso, LinearRegression, Ridge, RidgeCV
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GridSearchCV, KFold, cross_validate, learning_curve
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler
from sklearn.tree import DecisionTreeRegressor

from . import config as C
from .data import get_housing_xy, load_housing, load_housing_raw, make_housing_splits, save_splits
from .preprocess import build_housing_preprocessor
from .utils import save_fig, save_table

warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=ConvergenceWarning)
warnings.filterwarnings("ignore", message=".*unknown categories.*")   # rare ISLAND level

T, CAP = C.HOUSING_TARGET, C.HOUSING_TARGET_CAP
CV = KFold(C.CV_FOLDS, shuffle=True, random_state=C.SEED)
SCORING = {"rmse": "neg_root_mean_squared_error", "mae": "neg_mean_absolute_error", "r2": "r2"}
SELECT = "rmse"
RIDGE_ALPHAS = np.logspace(-3, 5, 33)
LASSO_ALPHAS = np.logspace(0, 5, 26)      # Lasso alpha is on the scale of the target (USD)
RF_TREES = 200
N_JOBS = -1
LINEAR = ["OLS", "Ridge", "Lasso"]
BEST_FILE = C.ROOT / "results" / "q3_best_params.json"


# ----------------------------------------------------------------------------- helpers
def rmse(y, p):
    return float(np.sqrt(mean_squared_error(y, p)))


def reg_metrics(y, p, prefix=""):
    return {f"{prefix}MAE": mean_absolute_error(y, p), f"{prefix}RMSE": rmse(y, p),
            f"{prefix}R2": r2_score(y, p)}


def param_str(params: dict) -> str:
    out = []
    for k, v in params.items():
        k = k.replace("reg__", "")
        out.append(f"{k}={v:.4g}" if isinstance(v, float) else f"{k}={v}")
    return ", ".join(out) or "-"


def feature_names(pipe):
    return list(pipe.named_steps["pre"].named_steps["ct"].get_feature_names_out())


def fmt(v):
    if isinstance(v, (float, np.floating)):
        return f"{v:,.2f}"
    return str(v)


# ----------------------------------------------------------------------------- (a) audit + split
def audit(raw: pd.DataFrame, X_tr: pd.DataFrame):
    num = raw.select_dtypes("number")
    corr = num.drop(columns=T).corr().abs()
    rows = []
    for col in raw.columns:
        s = raw[col]
        is_num = pd.api.types.is_numeric_dtype(s)
        r = {"column": col, "role": "target" if col == T else "feature",
             "type": "numeric" if is_num else "categorical", "n_unique": s.nunique(),
             "n_missing": int(s.isna().sum()), "pct_missing": 100 * s.isna().mean()}
        notes = []
        if is_num:
            q1, q3 = s.quantile([.25, .75])
            iqr = q3 - q1
            r.update(min=s.min(), median=s.median(), max=s.max(), skew=s.skew(),
                     n_extreme_3IQR=int(((s < q1 - 3 * iqr) | (s > q3 + 3 * iqr)).sum()))
            n_at_max = int((s == s.max()).sum())
            if n_at_max > 0.002 * len(s):
                notes.append(f"{n_at_max} rows exactly at max {s.max():g}")
            if col != T:
                hi = corr[col].drop(col)
                hi = hi[hi >= 0.8]
                if len(hi):
                    notes.append("|r|>=0.8 with " + ", ".join(f"{k} ({v:.2f})" for k, v in hi.items()))
        else:
            notes.append(", ".join(f"{k}: {v}" for k, v in s.value_counts().items()))
        r["notes"] = "; ".join(notes)
        rows.append(r)
    save_table(pd.DataFrame(rows), "q3_audit_table", float_format="%.3f")

    y = raw[T]
    summ = [("rows", len(raw)), ("columns", raw.shape[1]),
            ("exact duplicate rows", int(raw.duplicated().sum())),
            ("numeric features", len(C.HOUSING_NUMERIC)),
            ("categorical features", len(C.HOUSING_CATEGORICAL)),
            ("rows with missing total_bedrooms", int(raw.total_bedrooms.isna().sum())),
            ("target mean (USD)", y.mean()), ("target median (USD)", y.median()),
            ("target std (USD)", y.std()), ("target skewness", y.skew()),
            (f"rows with target == {CAP}", int((y >= CAP).sum())),
            ("pct rows with target at cap", 100 * (y >= CAP).mean()),
            ("rows with housing_median_age == 52 (max)", int((raw.housing_median_age == 52).sum())),
            ("rows with median_income == 15.0001 (max)", int((raw.median_income >= 15.0001).sum()))]
    save_table(pd.DataFrame([(k, fmt(v)) for k, v in summ], columns=["quantity", "value"]),
               "q3_dataset_summary")

    # target distribution
    fig, ax = plt.subplots(1, 3, figsize=(12, 3.4))
    ax[0].hist(y, bins=60, color="tab:blue", alpha=.8)
    ax[0].axvline(CAP, c="tab:red", ls="--", lw=1, label=f"cap {CAP:,}")
    ax[0].set_xlabel("median_house_value (USD)"); ax[0].set_ylabel("count"); ax[0].legend()
    ax[0].set_title("Target")
    ax[1].hist(np.log(y), bins=60, color="tab:green", alpha=.8)
    ax[1].set_xlabel("log(median_house_value)"); ax[1].set_title("Log target")
    ax[2].scatter(raw.median_income, y, s=2, alpha=.15)
    ax[2].set_xlabel("median_income (10k USD)"); ax[2].set_ylabel("median_house_value (USD)")
    ax[2].set_title("Target vs. strongest predictor")
    fig.tight_layout()
    save_fig(fig, "q3_target_distribution")

    # correlation + VIF on the TRAINING partition only
    Xn = X_tr[C.HOUSING_NUMERIC].copy()
    Xn = Xn.fillna(Xn.median())
    R = Xn.corr()
    fig, ax = plt.subplots(figsize=(6.4, 5.2))
    im = ax.imshow(R.values, cmap="RdBu_r", vmin=-1, vmax=1)
    ax.set_xticks(range(len(R))); ax.set_xticklabels(R.columns, rotation=60, ha="right")
    ax.set_yticks(range(len(R))); ax.set_yticklabels(R.columns)
    for i in range(len(R)):
        for j in range(len(R)):
            ax.text(j, i, f"{R.values[i, j]:.2f}", ha="center", va="center", fontsize=7)
    fig.colorbar(im, ax=ax, shrink=.8)
    ax.set_title("Pearson correlation (training partition)")
    save_fig(fig, "q3_numeric_correlation")
    vif = np.diag(np.linalg.inv(R.values))
    save_table(pd.DataFrame({"feature": R.columns, "VIF": vif}).sort_values("VIF", ascending=False),
               "q3_vif", float_format="%.2f")


def split_table(df, sp):
    rows = []
    for part in ("train", "val", "test"):
        d = df.iloc[sp[part]]
        rows.append({"partition": part, "n": len(d), "pct": 100 * len(d) / len(df),
                     "target_mean": d[T].mean(), "target_median": d[T].median(),
                     "target_std": d[T].std(), "pct_at_cap": 100 * (d[T] >= CAP).mean(),
                     "n_missing_bedrooms": int(d.total_bedrooms.isna().sum())})
    return save_table(pd.DataFrame(rows), "q3_split_sizes", float_format="%.2f")


# ----------------------------------------------------------------------------- (b) models
def search_spaces():
    lin = build_housing_preprocessor(scale=True)
    tree = build_housing_preprocessor(scale=False)
    return {
        "Dummy (mean)": (Pipeline([("pre", lin), ("reg", DummyRegressor(strategy="mean"))]),
                         {"reg__strategy": ["mean"]}),
        "OLS": (Pipeline([("pre", lin), ("reg", LinearRegression())]),
                {"reg__fit_intercept": [True]}),
        "Ridge": (Pipeline([("pre", lin), ("reg", Ridge())]),
                  {"reg__alpha": list(RIDGE_ALPHAS)}),
        "Lasso": (Pipeline([("pre", lin), ("reg", Lasso(max_iter=50000, random_state=C.SEED))]),
                  {"reg__alpha": list(LASSO_ALPHAS)}),
        "Decision Tree": (Pipeline([("pre", tree), ("reg", DecisionTreeRegressor(random_state=C.SEED))]),
                          {"reg__max_depth": [2, 4, 6, 8, 10, 12, 15, 20, None],
                           "reg__min_samples_leaf": [1, 5, 10, 20, 50]}),
        "Random Forest": (Pipeline([("pre", tree), ("reg", RandomForestRegressor(
            n_estimators=RF_TREES, n_jobs=N_JOBS, random_state=C.SEED))]),
                          {"reg__max_features": [0.33, 0.5, 1.0],
                           "reg__min_samples_leaf": [1, 3, 5]}),
    }


def tune(X_tr, y_tr):
    searches, rows, best = {}, [], []
    for name, (pipe, grid) in search_spaces().items():
        gs = GridSearchCV(pipe, grid, scoring=SCORING, refit=SELECT, cv=CV, return_train_score=True,
                          n_jobs=1 if name == "Random Forest" else N_JOBS)
        t0 = time.perf_counter(); gs.fit(X_tr, y_tr); t = time.perf_counter() - t0
        searches[name] = gs
        res = pd.DataFrame(gs.cv_results_)
        for _, r in res.iterrows():
            rows.append({"model": name, "params": param_str(r["params"]),
                         "cv_rmse": -r["mean_test_rmse"], "cv_rmse_std": r["std_test_rmse"],
                         "cv_mae": -r["mean_test_mae"], "cv_r2": r["mean_test_r2"],
                         "cv_train_rmse": -r["mean_train_rmse"], "rank": int(r["rank_test_rmse"])})
        b = gs.best_index_
        best.append({"model": name, "best_params": param_str(gs.best_params_), "n_configs": len(res),
                     "cv_rmse": -res.mean_test_rmse[b], "cv_rmse_std": res.std_test_rmse[b],
                     "cv_mae": -res.mean_test_mae[b], "cv_mae_std": res.std_test_mae[b],
                     "cv_r2": res.mean_test_r2[b], "cv_r2_std": res.std_test_r2[b],
                     "cv_train_rmse": -res.mean_train_rmse[b], "search_s": t})
        print(f"  {name:15s} CV RMSE={-gs.best_score_:,.0f}  [{param_str(gs.best_params_)}]  ({t:.0f}s)")
    save_table(pd.DataFrame(rows), "q3_cv_grid_results", float_format="%.3f")
    save_table(pd.DataFrame(best), "q3_best_configurations", float_format="%.3f")
    return searches


def validate(searches, X_tr, y_tr, X_va, y_va):
    rows = []
    unc = (y_va < CAP).values
    for name, gs in searches.items():
        m = gs.best_estimator_
        t0 = time.perf_counter(); p = m.predict(X_va); t_pred = time.perf_counter() - t0
        r = {"model": name}
        r.update(reg_metrics(y_tr, m.predict(X_tr), "train_"))
        r.update(reg_metrics(y_va, p, "val_"))
        r.update({"val_MAE_uncapped": mean_absolute_error(y_va[unc], p[unc]),
                  "val_RMSE_uncapped": rmse(y_va[unc], p[unc]),
                  "fit_s": gs.refit_time_, "predict_s": t_pred})
        rows.append(r)
    return save_table(pd.DataFrame(rows), "q3_validation_metrics", float_format="%.3f")


# ----------------------------------------------------------------------------- (c) complexity
def complexity_tree_depth(X_tr, y_tr, X_va, y_va):
    rows = []
    for d in range(1, 26):
        pipe = Pipeline([("pre", build_housing_preprocessor(scale=False)),
                         ("reg", DecisionTreeRegressor(max_depth=d, random_state=C.SEED))])
        cv = cross_validate(pipe, X_tr, y_tr, cv=CV, scoring="neg_root_mean_squared_error",
                            return_train_score=True, n_jobs=N_JOBS)
        pipe.fit(X_tr, y_tr)
        rows.append({"max_depth": d, "n_leaves": pipe[-1].get_n_leaves(),
                     "train_rmse": rmse(y_tr, pipe.predict(X_tr)), "val_rmse": rmse(y_va, pipe.predict(X_va)),
                     "cv_train_rmse": -cv["train_score"].mean(), "cv_rmse": -cv["test_score"].mean(),
                     "cv_rmse_std": cv["test_score"].std()})
    tab = save_table(pd.DataFrame(rows), "q3_complexity_tree_depth", float_format="%.1f")
    fig, ax = plt.subplots(figsize=(6.4, 3.8))
    ax.plot(tab.max_depth, tab.train_rmse, "o-", ms=3, label="training (full train fit)")
    ax.plot(tab.max_depth, tab.val_rmse, "s-", ms=3, label="validation")
    ax.plot(tab.max_depth, tab.cv_rmse, "--", c="gray", label="5-fold CV (mean ± std)")
    ax.fill_between(tab.max_depth, tab.cv_rmse - tab.cv_rmse_std, tab.cv_rmse + tab.cv_rmse_std,
                    color="gray", alpha=.2)
    best = tab.loc[tab.cv_rmse.idxmin(), "max_depth"]
    ax.axvline(best, c="k", ls=":", lw=.8, label=f"min CV RMSE (depth {best})")
    ax.set_xlabel("max_depth (min_samples_leaf=1)"); ax.set_ylabel("RMSE (USD)")
    ax.set_title("Decision tree: complexity curve"); ax.legend(fontsize=8)
    save_fig(fig, "q3_complexity_tree_depth")
    return tab


def complexity_poly_degree(X_tr, y_tr, X_va, y_va, degrees=(1, 2, 3, 4)):
    rows = []
    for deg in degrees:
        for label, reg in [("OLS", LinearRegression()),
                           ("Ridge (alpha by GCV on train)", RidgeCV(alphas=RIDGE_ALPHAS))]:
            pipe = Pipeline([("pre", build_housing_preprocessor(scale=True)),
                             ("poly", PolynomialFeatures(deg, include_bias=False)),
                             ("scale", StandardScaler()), ("reg", reg)])
            t0 = time.perf_counter(); pipe.fit(X_tr, y_tr); t = time.perf_counter() - t0
            rows.append({"model": label, "degree": deg, "n_features": pipe["poly"].n_output_features_,
                         "alpha": getattr(pipe[-1], "alpha_", np.nan),
                         "train_rmse": rmse(y_tr, pipe.predict(X_tr)),
                         "val_rmse": rmse(y_va, pipe.predict(X_va)), "fit_s": t})
            print(f"    poly deg={deg} {label:30s} train={rows[-1]['train_rmse']:,.0f} val={rows[-1]['val_rmse']:,.0f}")
    tab = save_table(pd.DataFrame(rows), "q3_complexity_poly_degree", float_format="%.3f")
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.6), sharey=True)
    for a, (label, g) in zip(ax, tab.groupby("model", sort=False)):
        a.plot(g.degree, g.train_rmse, "o-", label="training")
        a.plot(g.degree, g.val_rmse, "s-", label="validation")
        a.set_yscale("log"); a.set_xticks(list(degrees)); a.set_xlabel("polynomial degree")
        a.set_title(label); a.legend()
    ax[0].set_ylabel("RMSE (USD, log scale)")
    fig.suptitle("Polynomial regression: complexity curve")
    fig.tight_layout()
    save_fig(fig, "q3_complexity_poly_degree")
    return tab


def learning_curves(searches, X_tr, y_tr, models=("Ridge", "Decision Tree", "Random Forest")):
    rows = []
    fig, ax = plt.subplots(1, len(models), figsize=(4.2 * len(models), 3.5), sharey=True)
    for a, name in zip(ax, models):
        ns, tr, te = learning_curve(clone(searches[name].best_estimator_), X_tr, y_tr,
                                    train_sizes=np.linspace(0.1, 1.0, 6), cv=CV,
                                    scoring="neg_root_mean_squared_error", shuffle=True,
                                    random_state=C.SEED, n_jobs=1 if name == "Random Forest" else N_JOBS)
        tr, te = -tr, -te
        for n, a_tr, a_te in zip(ns, tr, te):
            rows.append({"model": name, "n_train": n, "train_rmse": a_tr.mean(), "train_rmse_std": a_tr.std(),
                         "cv_rmse": a_te.mean(), "cv_rmse_std": a_te.std()})
        a.plot(ns, tr.mean(1), "o-", label="training")
        a.fill_between(ns, tr.mean(1) - tr.std(1), tr.mean(1) + tr.std(1), alpha=.2)
        a.plot(ns, te.mean(1), "s-", label="CV validation fold")
        a.fill_between(ns, te.mean(1) - te.std(1), te.mean(1) + te.std(1), alpha=.2)
        a.set_title(f"{name}\n[{param_str(searches[name].best_params_)}]", fontsize=8)
        a.set_xlabel("training examples")
    ax[0].set_ylabel("RMSE (USD)"); ax[0].legend()
    fig.tight_layout()
    save_fig(fig, "q3_learning_curves")
    return save_table(pd.DataFrame(rows), "q3_learning_curves", float_format="%.1f")


# ----------------------------------------------------------------------------- (d) regularization
def regularization(searches, X_tr, y_tr):
    summ, curves = [], {}
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.6))
    for a, name in zip(ax, ["Ridge", "Lasso"]):
        res = pd.DataFrame(searches[name].cv_results_)
        al = res["param_reg__alpha"].astype(float).values
        o = np.argsort(al)
        al, m, s = al[o], -res.mean_test_rmse.values[o], res.std_test_rmse.values[o]
        tr = -res.mean_train_rmse.values[o]
        i = int(np.argmin(m))
        one_se = al[m <= m[i] + s[i] / np.sqrt(C.CV_FOLDS)].max()     # largest alpha within 1 SE
        curves[name] = (al, m)
        summ.append({"model": name, "alpha_grid": f"logspace [{al.min():g}, {al.max():g}], {len(al)} values",
                     "best_alpha": al[i], "best_cv_rmse": m[i], "best_cv_rmse_std": s[i],
                     "one_se_alpha": one_se, "cv_rmse_at_one_se": m[al == one_se][0]})
        a.plot(al, tr, "o-", ms=3, label="CV training folds")
        a.plot(al, m, "s-", ms=3, label="CV validation folds")
        a.fill_between(al, m - s, m + s, alpha=.2)
        a.axvline(al[i], c="k", ls=":", lw=.8, label=f"best alpha={al[i]:.3g}")
        a.axvline(one_se, c="tab:red", ls=":", lw=.8, label=f"1-SE alpha={one_se:.3g}")
        a.set_xscale("log"); a.set_xlabel("alpha"); a.set_title(name); a.legend(fontsize=7)
    ax[0].set_ylabel("RMSE (USD)")
    fig.tight_layout()
    save_fig(fig, "q3_regularization_cv")
    summ = save_table(pd.DataFrame(summ), "q3_regularization_summary", float_format="%.4g")

    # coefficient paths on the (train-fitted) standardized design matrix
    pre = build_housing_preprocessor(scale=True)
    Z = pre.fit_transform(X_tr)
    names = list(pre.named_steps["ct"].get_feature_names_out())
    rc = np.array([Ridge(alpha=a).fit(Z, y_tr).coef_ for a in RIDGE_ALPHAS])
    lc = np.array([Lasso(alpha=a, max_iter=50000, random_state=C.SEED).fit(Z, y_tr).coef_
                   for a in LASSO_ALPHAS])
    best = dict(zip(summ.model, summ.best_alpha))
    colors = plt.cm.tab20(np.linspace(0, 1, len(names)))
    fig, ax = plt.subplots(1, 3, figsize=(15, 4))
    for a, al, cf, name in [(ax[0], RIDGE_ALPHAS, rc, "Ridge"), (ax[1], LASSO_ALPHAS, lc, "Lasso")]:
        for j, f in enumerate(names):
            a.plot(al, cf[:, j], c=colors[j], label=f)
        a.axvline(best[name], c="k", ls=":", lw=.8)
        a.axhline(0, c="gray", lw=.5)
        a.set_xscale("log"); a.set_xlabel("alpha")
        a.set_title(f"{name} coefficient path")
    ax[0].set_ylabel("coefficient (USD per SD; dummies: vs. <1H OCEAN)")
    nz = (lc != 0).sum(1)
    ax[2].step(LASSO_ALPHAS, nz, where="mid")
    ax[2].axvline(best["Lasso"], c="k", ls=":", lw=.8)
    ax[2].set_xscale("log"); ax[2].set_xlabel("alpha"); ax[2].set_ylabel("non-zero coefficients")
    ax[2].set_title("Lasso sparsity")
    fig.tight_layout()
    fig.legend(*ax[0].get_legend_handles_labels(), fontsize=7, loc="center left", bbox_to_anchor=(1.0, 0.5))
    save_fig(fig, "q3_coefficient_paths")
    lasso_cv = dict(zip(*curves["Lasso"]))
    save_table(pd.DataFrame({"alpha": LASSO_ALPHAS, "n_nonzero": nz,
                             "cv_rmse": [lasso_cv.get(a, np.nan) for a in LASSO_ALPHAS],
                             "zeroed_features": [", ".join(f for f, c in zip(names, row) if c == 0)
                                                 for row in lc]}),
               "q3_lasso_sparsity", float_format="%.4g")

    # coefficient table: OLS vs Ridge vs Lasso (CV-best) vs Lasso (1-SE)
    one_se_lasso = clone(searches["Lasso"].best_estimator_).set_params(
        reg__alpha=float(summ.set_index("model").loc["Lasso", "one_se_alpha"])).fit(X_tr, y_tr)
    models = {"OLS": searches["OLS"].best_estimator_, "Ridge (CV-best)": searches["Ridge"].best_estimator_,
              "Lasso (CV-best)": searches["Lasso"].best_estimator_, "Lasso (1-SE)": one_se_lasso}
    coef = pd.DataFrame({"feature": names})
    for k, m in models.items():
        assert feature_names(m) == names
        coef[k] = m[-1].coef_
    extra = [{"feature": "(intercept)", **{k: m[-1].intercept_ for k, m in models.items()}},
             {"feature": "L1 norm", **{k: np.abs(m[-1].coef_).sum() for k, m in models.items()}},
             {"feature": "L2 norm", **{k: np.sqrt((m[-1].coef_ ** 2).sum()) for k, m in models.items()}},
             {"feature": "n zero coefficients", **{k: float((m[-1].coef_ == 0).sum()) for k, m in models.items()}}]
    coef = pd.concat([coef, pd.DataFrame(extra)], ignore_index=True)
    save_table(coef, "q3_coefficients", float_format="%.1f")
    return summ, models


def coefficient_stability(searches, X_tr, y_tr, n_boot=100,
                          show=("total_rooms", "total_bedrooms", "population", "households",
                                "latitude", "longitude", "median_income")):
    """Refit OLS / Ridge / Lasso (fixed CV-best alphas) on bootstrap resamples of the TRAINING
    partition and record coefficient variability, focusing on the highly correlated predictors."""
    rng = np.random.default_rng(C.SEED)
    est = {k: searches[k].best_estimator_ for k in LINEAR}
    recs = []
    for b in range(n_boot):
        idx = rng.integers(0, len(y_tr), len(y_tr))
        Xb, yb = X_tr.iloc[idx], y_tr.iloc[idx]
        for name, e in est.items():
            m = clone(e).fit(Xb, yb)
            recs += [(b, name, f, c) for f, c in zip(feature_names(m), m[-1].coef_)]
    df = pd.DataFrame(recs, columns=["boot", "model", "feature", "coef"])
    g = df.groupby(["feature", "model"], sort=False).coef
    tab = pd.DataFrame({"mean": g.mean(), "std": g.std(),
                        "cv_pct": 100 * g.std() / g.mean().abs(),
                        "pct_zero": g.apply(lambda c: 100 * (c == 0).mean()),
                        "pct_sign_flip": g.apply(lambda c: 100 * min((c > 0).mean(), (c < 0).mean()))}
                       ).reset_index()
    save_table(tab, "q3_coef_stability", float_format="%.1f")
    fig, ax = plt.subplots(1, len(show), figsize=(2.2 * len(show), 3.4))
    for a, f in zip(ax, show):
        d = [df[(df.feature == f) & (df.model == k)].coef.values for k in LINEAR]
        a.boxplot(d, tick_labels=LINEAR, showfliers=False)
        a.axhline(0, c="gray", lw=.5); a.set_title(f, fontsize=9); a.tick_params(axis="x", labelsize=7)
    ax[0].set_ylabel("coefficient (USD per SD)")
    fig.suptitle(f"Coefficient variability over {n_boot} bootstrap resamples of the training partition")
    fig.tight_layout()
    save_fig(fig, "q3_coef_stability")
    return tab


# ----------------------------------------------------------------------------- (e) residuals
def add_ratios(X):
    return X.assign(rooms_per_household=X.total_rooms / X.households,
                    bedrooms_per_room=X.total_bedrooms / X.total_rooms,
                    population_per_household=X.population / X.households)


def residual_analysis(searches, X_tr, y_tr, X_va, y_va, k=10):
    cands = {n: g for n, g in searches.items() if not n.startswith("Dummy")}
    final = max(cands, key=lambda n: cands[n].best_score_)          # best CV RMSE (score = -RMSE)
    lin = max(LINEAR, key=lambda n: searches[n].best_score_)
    models = [lin, final]
    P = {n: searches[n].best_estimator_.predict(X_va) for n in models}
    capped = (y_va >= CAP).values

    fig, ax = plt.subplots(1, 2, figsize=(10, 4.4), sharex=True, sharey=True)
    for a, n in zip(ax, models):
        a.scatter(y_va[~capped], P[n][~capped], s=3, alpha=.25, label="target < cap")
        a.scatter(y_va[capped], P[n][capped], s=5, alpha=.6, c="tab:red", label="target at cap")
        lim = [min(y_va.min(), P[n].min()), max(y_va.max(), P[n].max())]
        a.plot(lim, lim, "k--", lw=.8)
        a.set_xlabel("actual (USD)"); a.set_title(f"{n} - validation")
    ax[0].set_ylabel("predicted (USD)"); ax[0].legend(fontsize=8)
    fig.tight_layout()
    save_fig(fig, "q3_pred_vs_actual")

    fig, ax = plt.subplots(1, 2, figsize=(10, 4.2), sharey=True)
    for a, n in zip(ax, models):
        r = y_va.values - P[n]
        a.scatter(P[n][~capped], r[~capped], s=3, alpha=.25, label="target < cap")
        a.scatter(P[n][capped], r[capped], s=5, alpha=.6, c="tab:red", label="target at cap")
        a.axhline(0, c="k", lw=.8)
        bins = np.quantile(P[n], np.linspace(0, 1, 21))
        b = np.clip(np.digitize(P[n], bins[1:-1]), 0, 19)
        mid = [P[n][b == i].mean() for i in range(20)]
        med = [np.median(r[b == i]) for i in range(20)]
        a.plot(mid, med, "o-", c="tab:orange", ms=3, label="binned median residual")
        a.set_xlabel("predicted (USD)"); a.set_title(f"{n} - validation")
    ax[0].set_ylabel("residual = actual - predicted (USD)"); ax[0].legend(fontsize=8)
    fig.tight_layout()
    save_fig(fig, "q3_residuals_vs_pred")

    fig, ax = plt.subplots(figsize=(6, 3.4))
    for n in models:
        ax.hist(y_va.values - P[n], bins=80, alpha=.5, label=n, density=True)
    ax.set_xlabel("residual (USD)"); ax.set_ylabel("density"); ax.legend()
    ax.set_title("Validation residual distribution")
    save_fig(fig, "q3_residual_distribution")

    # largest validation residuals of the finalized candidate
    Xr = add_ratios(X_va)
    df = Xr.assign(actual=y_va, **{f"pred_{n}": P[n] for n in models})
    df[f"resid_{final}"] = df.actual - P[final]
    df[f"resid_{lin}"] = df.actual - P[lin]
    top = df.reindex(df[f"resid_{final}"].abs().sort_values(ascending=False).index[:k])
    cols = ["longitude", "latitude", "ocean_proximity", "housing_median_age", "median_income",
            "households", "rooms_per_household", "bedrooms_per_room", "population_per_household",
            "actual", f"pred_{final}", f"resid_{final}", f"pred_{lin}", f"resid_{lin}"]
    top = top[cols].rename_axis("row_id").reset_index()
    save_table(top, "q3_largest_residuals", float_format="%.2f")

    # residuals by segment (quartile edges from the TRAINING partition)
    inc_edges = np.quantile(X_tr.median_income, [.25, .5, .75])
    seg = {"ocean_proximity": X_va.ocean_proximity.values,
           "target at cap": np.where(capped, "yes", "no"),
           "median_income quartile (train edges)": np.array(["Q1", "Q2", "Q3", "Q4"])[
               np.digitize(X_va.median_income, inc_edges)],
           "housing_median_age == 52": np.where(X_va.housing_median_age == 52, "yes", "no"),
           "total_bedrooms missing": np.where(X_va.total_bedrooms.isna(), "yes", "no")}
    rows = []
    for n in models:
        r = y_va.values - P[n]
        for s, lv in seg.items():
            for level in sorted(pd.unique(lv)):
                mask = lv == level
                rows.append({"model": n, "segment": s, "level": level, "n": int(mask.sum()),
                             "mean_residual": r[mask].mean(), "MAE": np.abs(r[mask]).mean(),
                             "RMSE": np.sqrt((r[mask] ** 2).mean())})
    seg_tab = save_table(pd.DataFrame(rows), "q3_residuals_by_segment", float_format="%.0f")
    return final, lin, top, seg_tab


# ----------------------------------------------------------------------------- improvement experiment
VARIANTS = [("baseline", {}, False),
            ("+ ratio features", {"ratios": True}, False),
            ("+ log1p counts", {"log_counts": True}, False),
            ("+ ratios + log1p counts", {"ratios": True, "log_counts": True}, False),
            ("log target", {}, True),
            ("ratios + log1p counts + log target", {"ratios": True, "log_counts": True}, True)]


def improvement_experiment(searches, X_tr, y_tr, X_va, y_va):
    """Controlled: the learner and its hyper-parameters are fixed; only ONE thing changes per row
    (feature construction and/or a log transform of the target, inverted before scoring in USD)."""
    rf_params = {k.replace("reg__", ""): v for k, v in searches["Random Forest"].best_params_.items()}
    learners = {"Ridge (alpha by GCV on train)": (True, lambda: RidgeCV(alphas=RIDGE_ALPHAS)),
                f"Random Forest ({param_str(rf_params)})": (False, lambda: RandomForestRegressor(
                    n_estimators=RF_TREES, n_jobs=N_JOBS, random_state=C.SEED, **rf_params))}
    rows = []
    for lname, (scale, make) in learners.items():
        is_rf = lname.startswith("Random")
        for vname, kw, log_y in VARIANTS:
            reg = make()
            if log_y:
                reg = TransformedTargetRegressor(regressor=reg, func=np.log, inverse_func=np.exp)
            pipe = Pipeline([("pre", build_housing_preprocessor(scale=scale, **kw)), ("reg", reg)])
            cv = cross_validate(pipe, X_tr, y_tr, cv=CV, scoring=SCORING, n_jobs=1 if is_rf else N_JOBS)
            pipe.fit(X_tr, y_tr)
            r = {"learner": lname, "variant": vname, "cv_rmse": -cv["test_rmse"].mean(),
                 "cv_rmse_std": cv["test_rmse"].std(), "cv_mae": -cv["test_mae"].mean(),
                 "cv_r2": cv["test_r2"].mean()}
            r.update(reg_metrics(y_va, pipe.predict(X_va), "val_"))
            rows.append(r)
            print(f"    {lname[:13]:13s} {vname:36s} CV RMSE={r['cv_rmse']:,.0f}  val RMSE={r['val_RMSE']:,.0f}")
    tab = save_table(pd.DataFrame(rows), "q3_improvement_experiment", float_format="%.3f")
    fig, ax = plt.subplots(1, 2, figsize=(11, 3.8), sharey=False)
    for a, (lname, g) in zip(ax, tab.groupby("learner", sort=False)):
        x = np.arange(len(g))
        a.bar(x - .2, g.cv_rmse, .4, yerr=g.cv_rmse_std, capsize=3, label="5-fold CV (train)")
        a.bar(x + .2, g.val_RMSE, .4, label="validation")
        a.set_xticks(x); a.set_xticklabels(g.variant, rotation=30, ha="right", fontsize=7)
        lo = min(g.cv_rmse.min(), g.val_RMSE.min())
        a.set_ylim(lo * .9, max(g.cv_rmse.max(), g.val_RMSE.max()) * 1.03)
        a.set_title(lname, fontsize=9)
    ax[0].set_ylabel("RMSE (USD)"); ax[0].legend(fontsize=8)
    fig.tight_layout()
    save_fig(fig, "q3_improvement_experiment")
    return tab


# ----------------------------------------------------------------------------- optional final test
def final_test(searches, X_te, y_te):
    rows = [{"model": n, **reg_metrics(y_te, g.best_estimator_.predict(X_te), "test_")}
            for n, g in searches.items()]
    return save_table(pd.DataFrame(rows), "q3_test_metrics", float_format="%.3f")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--final-test", action="store_true",
                    help="ONE final evaluation of the frozen Q3 models on the housing test partition")
    args = ap.parse_args()
    test_done = C.TABLES / "q3_test_metrics.csv"
    if args.final_test and test_done.exists():
        raise SystemExit(f"[Q3] REFUSED: {test_done.name} exists - the housing test partition has already been used once.")

    raw, df = load_housing_raw(), load_housing()
    sp = make_housing_splits(df)
    save_splits(sp, "housing")
    X_tr, y_tr, X_va, y_va, X_te, y_te = get_housing_xy()
    if not args.final_test:
        del X_te, y_te                       # test partition is not touched during development
    print(f"[Q3] train={len(y_tr)} val={len(y_va)} test={len(sp['test'])} (test unused)")
    print("[Q3a] audit + split")
    audit(raw, X_tr)
    print(split_table(df, sp).to_string(index=False))
    print("[Q3b] tuning (5-fold KFold CV on train, select by RMSE)")
    searches = tune(X_tr, y_tr)
    val = validate(searches, X_tr, y_tr, X_va, y_va)
    print(val[["model", "train_RMSE", "val_MAE", "val_RMSE", "val_R2"]].to_string(index=False))
    print("[Q3c] complexity curves")
    complexity_tree_depth(X_tr, y_tr, X_va, y_va)
    complexity_poly_degree(X_tr, y_tr, X_va, y_va)
    learning_curves(searches, X_tr, y_tr)
    print("[Q3d] regularization")
    summ, _ = regularization(searches, X_tr, y_tr)
    print(summ.to_string(index=False))
    coefficient_stability(searches, X_tr, y_tr)
    print("[Q3e] residual analysis")
    final, lin, top, _ = residual_analysis(searches, X_tr, y_tr, X_va, y_va)
    print(f"  finalized candidate (best CV RMSE): {final}; best linear: {lin}")
    print("[Q3] controlled improvement experiment")
    improvement_experiment(searches, X_tr, y_tr, X_va, y_va)
    BEST_FILE.write_text(json.dumps({n: {"params": param_str(g.best_params_), "cv_rmse": -g.best_score_}
                                     for n, g in searches.items()}, indent=2))
    if args.final_test:
        print("[Q3] FINAL test evaluation (frozen models)")
        print(final_test(searches, X_te, y_te).to_string(index=False))
        from datetime import datetime, timezone
        (C.ROOT / "results" / "q3_test_log.json").write_text(json.dumps(
            {"run_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"), "n_test": int(len(y_te)),
             "models": list(searches), "note": "one-time evaluation of the CV-selected Q3 models (fitted on train)"}, indent=2))


if __name__ == "__main__":
    main()
