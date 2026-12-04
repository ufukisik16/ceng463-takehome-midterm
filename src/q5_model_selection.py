"""Question 5 - Robustness, statistical comparison and model selection (Bank Marketing).

Two modes:
  python -m src.q5_model_selection               (a)-(d): train + validation only; writes results/q5_frozen.json
  python -m src.q5_model_selection --final-test  (e): ONE evaluation of all frozen candidates on the test partition

Candidates (finalized in Q2 / Q4, hyper-parameters read from results/q2_best_params.json and
results/q4_best_params.json - nothing is re-tuned here):
  Logistic Regression  - Q2 CV-selected config (class_weight=balanced), one-hot + scaling, threshold 0.5
  Categorical NB       - Q2 CV-selected config, quantile bins
  Random Forest, AdaBoost, Gradient Boosting - Q4 CV-selected configs, ordinal encoding
All candidates predict with the default decision rule (probability >= 0.5 / argmax).

(a) Same StratifiedKFold object as Q2/Q4 (5 folds, shuffled, seed 42) on TRAIN; per-fold scores + mean/std.
    Each model is then refitted once on the full TRAIN partition; these fitted models are reused for (b), (c), (e).
(b) MAIN robustness scenario - client-profile fields not recorded (validation rows only).
    Fields: age, job, marital, education, default, housing, loan (what the client tells the bank; campaign,
    previous-campaign and macro-economic fields are bank-side records and stay intact). At rate r every such
    cell is blanked independently: categoricals -> "unknown" (a level every model saw in training),
    age -> NaN (filled by each pipeline's training-only median imputer). Rates r in MISSING_RATES,
    N_DRAWS seeded masks; the same uniform draws are used for every rate and every model, so the cells blanked
    at a lower rate are a subset of those at a higher rate and all models see identical perturbed rows.
    SUPPLEMENTARY scenario (q5_noise_*): additive Gaussian noise on the numeric features,
    x' = x + s * sd_j * z, sd_j = training SD; pdays = 999 left unchanged (sd/clip range on non-sentinel
    training values); integer columns rounded; clipped to the training [min, max]; same z for every
    severity and model. Severities s in SEVERITIES.
(c) Paired bootstrap of the Macro-F1 difference between the top-2 candidates by CV Macro-F1.
    Sampling unit: one validation row (prediction pairs stay together). B = N_BOOT resamples, percentile CI.
    Supplementary: the same for all pairs, and on out-of-fold (TRAIN CV) predictions.
(d) Multi-criteria table + weight sensitivity; judgment inputs live in src/q5_criteria.py (Ufuk).
(e) see --final-test.

Outputs: results/tables/q5_*, results/figures/q5_*, results/q5_frozen.json.
"""
import argparse
import hashlib
import json
import re
import sys
import time
import warnings
from datetime import datetime, timezone

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.base import clone
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.pipeline import Pipeline

from . import config as C
from . import q5_criteria as QC
from .data import get_bank_xy
from .evaluation import classification_metrics, scores_of
from .preprocess import build_preprocessor
from .q2_classification import CV
from .q4_trees_ensembles import base_pipelines, nb_reference
from .utils import save_fig, save_table

warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=RuntimeWarning)

Q2_BEST = C.ROOT / "results" / "q2_best_params.json"
Q4_BEST = C.ROOT / "results" / "q4_best_params.json"
FROZEN = C.ROOT / "results" / "q5_frozen.json"
TEST_DONE = C.TABLES / "q5_test_metrics.csv"

N_JOBS = -1
SEVERITIES = [0.0, 0.1, 0.25, 0.5, 1.0]          # supplementary noise scenario
MISSING_RATES = [0.0, 0.1, 0.2, 0.4, 0.6]        # MAIN scenario: client fields not recorded
CLIENT_FIELDS = ["age", "job", "marital", "education", "default", "housing", "loan"]
N_DRAWS = 5
N_BOOT = 2000
INT_COLS = ["age", "campaign", "pdays", "previous"]
CANDIDATES = ["Logistic Regression", "Categorical NB", "Random Forest", "AdaBoost", "Gradient Boosting"]
# fixed colour + marker per model (colour follows the entity in every Q5 figure)
STYLE = {"Logistic Regression": ("#257de0", "o"), "Categorical NB": ("#f47230", "s"),
         "Random Forest": ("#00b894", "^"), "AdaBoost": ("#f2a600", "D"), "Gradient Boosting": ("#ee7fac", "v")}
CRITERIA = ["performance", "robustness", "interpretability", "cost", "implementation_simplicity"]
HIGHER_BETTER = {"performance": True, "robustness": True, "interpretability": True, "cost": False,
                 "implementation_simplicity": True}


# --------------------------------------------------------------------------- candidates
def parse_params(s: str) -> dict:
    out = {}
    for kv in s.split(", "):
        k, v = kv.split("=", 1)
        try:
            v = float(v); v = int(v) if v.is_integer() else v
        except ValueError:
            pass
        out[k] = v
    return out


def candidates():
    """Rebuild the frozen candidates from the saved Q2/Q4 best parameters. Returns {name: (pipe, desc, prior_cv)}."""
    q2, q4 = json.loads(Q2_BEST.read_text()), json.loads(Q4_BEST.read_text())
    lr_p = parse_params(q2["Logistic Regression"]["params"])
    assert set(lr_p) == {"C", "class_weight"} and lr_p["class_weight"] == "balanced", lr_p
    lr = Pipeline([("pre", build_preprocessor("linear")),
                   ("clf", LogisticRegression(max_iter=3000, random_state=C.SEED, **lr_p))])
    nb, nb_desc = nb_reference()
    out = {"Logistic Regression": (lr, q2["Logistic Regression"]["params"], q2["Logistic Regression"]["cv_macro_f1"]),
           "Categorical NB": (nb, nb_desc, q2["Naive Bayes"]["cv_macro_f1"])}
    base = base_pipelines("ordinal")
    for n in ["Random Forest", "AdaBoost", "Gradient Boosting"]:
        assert q4[n]["encoding"] == "ordinal"
        out[n] = (base[n].set_params(**q4[n]["params"]), q4[n]["params_str"], q4[n]["cv_macro_f1"])
    return out


def mf1(y, p):
    return f1_score(y, p, average="macro", zero_division=0)


# --------------------------------------------------------------------------- (a) CV
def _fold(name, est, X, y, k, tr, te):
    warnings.filterwarnings("ignore", category=UserWarning)     # joblib workers do not inherit the filters
    m = clone(est).fit(X.iloc[tr], y.iloc[tr])
    pred, score = m.predict(X.iloc[te]), scores_of(m, X.iloc[te])
    met = classification_metrics(y.iloc[te].values, pred, score)
    return name, k, te, pred, score, met


def cross_validation(cands, X_tr, y_tr):
    folds = list(CV.split(X_tr, y_tr))
    jobs = [delayed(_fold)(n, est, X_tr, y_tr, k, tr, te)
            for n, (est, _, _) in cands.items() for k, (tr, te) in enumerate(folds)]
    res = Parallel(n_jobs=N_JOBS)(jobs)
    fold_rows, oof = [], {n: np.full(len(y_tr), -1) for n in cands}
    for n, k, te, pred, score, met in res:
        oof[n][te] = pred
        fold_rows.append({"model": n, "fold": k + 1, "macro_f1": met["macro_f1"], "accuracy": met["accuracy"],
                          "roc_auc": met["roc_auc"], "pr_auc": met["pr_auc"], "recall_1": met["recall_1"],
                          "precision_1": met["precision_1"]})
    folds_tab = pd.DataFrame(fold_rows).sort_values(["model", "fold"])
    save_table(folds_tab, "q5_cv_folds")
    summ = []
    for n in cands:
        g = folds_tab[folds_tab.model == n]
        row = {"model": n, "params": cands[n][1]}
        for m in ["macro_f1", "accuracy", "roc_auc", "pr_auc"]:
            row[f"cv_{m}_mean"], row[f"cv_{m}_std"] = g[m].mean(), g[m].std(ddof=0)
        row["cv_macro_f1_min"], row["cv_macro_f1_max"] = g.macro_f1.min(), g.macro_f1.max()
        row["prior_cv_macro_f1 (Q2/Q4)"] = cands[n][2]
        row["oof_pooled_macro_f1"] = mf1(y_tr.values, oof[n])
        summ.append(row)
    summ = pd.DataFrame(summ)
    # reproducibility check: same CV object + same params must reproduce the Q2/Q4 CV scores
    summ["abs_diff_vs_prior"] = (summ.cv_macro_f1_mean - summ["prior_cv_macro_f1 (Q2/Q4)"]).abs()
    save_table(summ, "q5_cv_summary")
    return folds_tab, summ, oof


def plot_cv(folds_tab, summ):
    fig, ax = plt.subplots(figsize=(7.2, 3.4))
    order = summ.sort_values("cv_macro_f1_mean").model.tolist()
    for i, n in enumerate(order):
        c, mk = STYLE[n]
        v = folds_tab[folds_tab.model == n].macro_f1.values
        ax.scatter(v, np.full(len(v), i), s=36, color=c, marker=mk, alpha=.55, edgecolors="white", linewidths=.8)
        s = summ.set_index("model").loc[n]
        ax.errorbar(s.cv_macro_f1_mean, i, xerr=s.cv_macro_f1_std, fmt="|", color="#191919", ms=14, capsize=4, lw=1.2)
        ax.annotate(f"{s.cv_macro_f1_mean:.3f} ± {s.cv_macro_f1_std:.3f}", (s.cv_macro_f1_max, i),
                    xytext=(8, 0), textcoords="offset points", va="center", fontsize=8, color="#191919")
    ax.set_yticks(range(len(order)), order, fontsize=8)
    ax.set_xlabel("Macro-F1 per CV fold (5-fold stratified, training partition)")
    ax.grid(axis="x", color="#e6e6e6", lw=.6); ax.set_axisbelow(True)
    xmin, xmax = folds_tab.macro_f1.min(), folds_tab.macro_f1.max()
    ax.set_xlim(xmin - .005, xmax + .03)
    ax.set_title("Dots: individual folds; bar: mean ± std", fontsize=8, color="#666666", loc="left")
    save_fig(fig, "q5_cv_folds")


# --------------------------------------------------------------------------- fit on train, validation
def fit_all(cands, X_tr, y_tr, X_ev, y_ev, n_pred_repeats=3):
    """Fit each candidate once on TRAIN (single-threaded, sequential => comparable timings)."""
    fitted, rows, preds, scores = {}, [], {}, {}
    for n, (est, desc, _) in cands.items():
        m = clone(est)
        t0 = time.perf_counter(); m.fit(X_tr, y_tr); t_fit = time.perf_counter() - t0
        ts = []
        for _ in range(n_pred_repeats):
            t0 = time.perf_counter(); p = m.predict(X_ev); s = scores_of(m, X_ev); ts.append(time.perf_counter() - t0)
        met = classification_metrics(y_ev.values, p, s)
        rows.append({"model": n, **met, "fit_s": t_fit, "predict_s": float(np.median(ts))})
        fitted[n], preds[n], scores[n] = m, p, s
    return fitted, pd.DataFrame(rows), preds, scores


# --------------------------------------------------------------------------- (b) robustness
def noise_stats(X_tr):
    st = {}
    for c in C.BANK_NUMERIC:
        x = X_tr[c].astype(float)
        if c == "pdays":
            x = x[x != C.PDAYS_SENTINEL]
        st[c] = {"sd": float(x.std(ddof=0)), "lo": float(x.min()), "hi": float(x.max())}
    return st


def corrupt(X, severity, z, st):
    """Return a corrupted copy of X. z: (n_rows, n_numeric) standard-normal draws shared by all severities/models."""
    Xc = X.copy()
    if severity == 0:
        return Xc
    for j, c in enumerate(C.BANK_NUMERIC):
        x = Xc[c].to_numpy(dtype=float).copy()
        mask = x != C.PDAYS_SENTINEL if c == "pdays" else np.ones(len(x), bool)
        x_new = x + severity * st[c]["sd"] * z[:, j]
        if c in INT_COLS:
            x_new = np.round(x_new)
        x_new = np.clip(x_new, st[c]["lo"], st[c]["hi"])
        x[mask] = x_new[mask]
        Xc[c] = x
    return Xc


def blank_client_fields(X, rate, u):
    """MAIN scenario: client-profile fields not recorded. u: (n_rows, n_fields) uniform draws shared by all
    rates/models, so the blanked cells at a lower rate are a subset of those at a higher rate."""
    Xc = X.copy()
    if rate == 0:
        return Xc
    for j, c in enumerate(CLIENT_FIELDS):
        mask = u[:, j] < rate
        if c in C.BANK_CATEGORICAL:
            Xc[c] = Xc[c].where(~mask, "unknown")
        else:
            Xc[c] = Xc[c].astype(float).where(~mask, np.nan)
    return Xc


def _changed(Xc, X0, c):
    a, b = Xc[c].to_numpy(), X0[c].to_numpy()
    same = (a == b) | (pd.isna(a) & pd.isna(b))
    return float((~same).mean())


def robustness(fitted, X_tr, X_va, y_va, scenario):
    """Run one corruption scenario on the validation rows; identical perturbed rows for every model."""
    if scenario == "missing":
        grid, cols, prefix = MISSING_RATES, CLIENT_FIELDS, "q5_robustness"
        draw = lambda d: np.random.default_rng(C.SEED + 100 + d).random((len(X_va), len(CLIENT_FIELDS)))  # noqa: E731
        apply = lambda X, s, r: blank_client_fields(X, s, r)  # noqa: E731
    elif scenario == "noise":
        st = noise_stats(X_tr)
        save_table(pd.DataFrame([{"feature": c, **v} for c, v in st.items()]), "q5_noise_stats")
        grid, cols, prefix = SEVERITIES, C.BANK_NUMERIC, "q5_noise_robustness"
        draw = lambda d: np.random.default_rng(C.SEED + d).standard_normal((len(X_va), len(C.BANK_NUMERIC)))  # noqa: E731
        apply = lambda X, s, r: corrupt(X, s, r, st)  # noqa: E731
    else:
        raise ValueError(scenario)
    rows, changed = [], []
    for d in range(N_DRAWS):
        r = draw(d)
        for s in grid:
            Xc = apply(X_va, s, r)
            changed.append({"draw": d, "severity": s, **{f"changed_{c}": _changed(Xc, X_va, c) for c in cols}})
            for n, m in fitted.items():
                p, sc = m.predict(Xc), scores_of(m, Xc)
                met = classification_metrics(y_va.values, p, sc)
                rows.append({"model": n, "severity": s, "draw": d, "macro_f1": met["macro_f1"],
                             "roc_auc": met["roc_auc"], "recall_1": met["recall_1"], "precision_1": met["precision_1"],
                             "accuracy": met["accuracy"]})
    raw = pd.DataFrame(rows)
    save_table(raw, f"{prefix}_raw")
    save_table(pd.DataFrame(changed).groupby("severity").mean().drop(columns="draw").reset_index(),
               f"{prefix}_changed_cells")
    agg = raw.groupby(["model", "severity"]).agg(
        macro_f1_mean=("macro_f1", "mean"), macro_f1_std=("macro_f1", lambda v: v.std(ddof=0)),
        roc_auc_mean=("roc_auc", "mean"), recall_1_mean=("recall_1", "mean"),
        precision_1_mean=("precision_1", "mean")).reset_index()
    clean = agg[agg.severity == 0].set_index("model").macro_f1_mean
    agg["retention"] = agg.macro_f1_mean / agg.model.map(clean)
    agg["drop_vs_clean"] = agg.model.map(clean) - agg.macro_f1_mean
    save_table(agg, prefix)
    top = max(grid)
    summary = (agg[agg.severity > 0].groupby("model")
               .agg(mean_retention=("retention", "mean"), mean_drop=("drop_vs_clean", "mean"))
               .join(agg[agg.severity == top].set_index("model")
                     [["macro_f1_mean", "retention"]].rename(columns={"macro_f1_mean": f"macro_f1_at_{top}",
                                                                      "retention": f"retention_at_{top}"}))
               .join(clean.rename("macro_f1_clean")).reset_index())
    save_table(summary, f"{prefix}_summary")
    return agg, summary


def plot_robustness(agg, scenario):
    if scenario == "missing":
        xlabel = "missing rate r  (share of client-field cells not recorded)"
        name, what = "q5_robustness", "missingness masks"
    else:
        xlabel = "noise severity s  (Gaussian noise, s × training SD, numeric features)"
        name, what = "q5_noise_robustness", "noise draws"
    fig, ax = plt.subplots(1, 2, figsize=(10.5, 3.8))
    sev = sorted(agg.severity.unique())
    for n in CANDIDATES:
        c, mk = STYLE[n]
        g = agg[agg.model == n].sort_values("severity")
        for a, col in ((ax[0], "macro_f1_mean"), (ax[1], "retention")):
            a.plot(g.severity, g[col], color=c, marker=mk, ms=6, lw=2, label=n,
                   markeredgecolor="white", markeredgewidth=.8)
            if col == "macro_f1_mean":
                a.fill_between(g.severity, g[col] - g.macro_f1_std, g[col] + g.macro_f1_std, color=c, alpha=.15, lw=0)
        ax[0].annotate(n, (g.severity.iloc[-1], g.macro_f1_mean.iloc[-1]), xytext=(6, 0),
                       textcoords="offset points", va="center", fontsize=7, color="#191919")
    ax[0].set_ylabel("Validation Macro-F1 (threshold 0.5)")
    ax[1].set_ylabel("Macro-F1 retention (corrupted / clean)")
    for a in ax:
        a.set_xlabel(xlabel)
        a.set_xticks(sev); a.grid(color="#e6e6e6", lw=.6); a.set_axisbelow(True)
    ax[0].set_xlim(-0.03 * max(sev), max(sev) * 1.32)
    ax[1].legend(fontsize=7, frameon=False, loc="lower left")
    ax[0].set_title(f"mean over {N_DRAWS} {what}; band = ±1 SD across draws", fontsize=8, color="#666666", loc="left")
    fig.tight_layout()
    save_fig(fig, name)


# --------------------------------------------------------------------------- (c) paired bootstrap
def _mf1_counts(y, p):
    tp = ((y == 1) & (p == 1)).sum(-1); tn = ((y == 0) & (p == 0)).sum(-1)
    fp = ((y == 0) & (p == 1)).sum(-1); fn = ((y == 1) & (p == 0)).sum(-1)
    f1_1 = np.where(2 * tp + fp + fn > 0, 2 * tp / np.maximum(2 * tp + fp + fn, 1), 0.0)
    f1_0 = np.where(2 * tn + fp + fn > 0, 2 * tn / np.maximum(2 * tn + fp + fn, 1), 0.0)
    return (f1_0 + f1_1) / 2


def bootstrap_indices(n, B, seed, chunk=250):
    rng = np.random.default_rng(seed)
    for start in range(0, B, chunk):
        yield rng.integers(0, n, size=(min(chunk, B - start), n), dtype=np.int32)


def paired_bootstrap(y, preds, pairs, B=N_BOOT, seed=C.SEED):
    """Same resampled row sets for every pair. Returns {pair: array of B differences (A - B)}."""
    y = np.asarray(y); P = {k: np.asarray(v) for k, v in preds.items()}
    diffs = {pr: [] for pr in pairs}
    for idx in bootstrap_indices(len(y), B, seed):
        yb = y[idx]
        cache = {k: _mf1_counts(yb, P[k][idx]) for k in {m for pr in pairs for m in pr}}
        for a, b in pairs:
            diffs[(a, b)].append(cache[a] - cache[b])
    return {pr: np.concatenate(v) for pr, v in diffs.items()}


def boot_rows(y, preds, diffs, partition):
    rows = []
    for (a, b), d in diffs.items():
        obs = mf1(y, preds[a]) - mf1(y, preds[b])
        lo, hi = np.percentile(d, [2.5, 97.5])
        rows.append({"partition": partition, "model_A": a, "model_B": b, "n_rows": len(y), "B": len(d),
                     "macro_f1_A": mf1(y, preds[a]), "macro_f1_B": mf1(y, preds[b]),
                     "observed_diff": obs, "boot_mean_diff": d.mean(), "boot_se": d.std(ddof=1),
                     "ci95_lo": lo, "ci95_hi": hi, "share_diff_le_0": float((d <= 0).mean()),
                     "disagree_rows": int((np.asarray(preds[a]) != np.asarray(preds[b])).sum())})
    return rows


def bootstrap_study(summ, y_va, val_preds, y_tr, oof):
    ranked = summ.sort_values("cv_macro_f1_mean", ascending=False).model.tolist()
    top2 = (ranked[0], ranked[1])
    main = paired_bootstrap(y_va, val_preds, [top2])
    rows = boot_rows(np.asarray(y_va), val_preds, main, "validation")
    save_table(pd.DataFrame(rows), "q5_bootstrap_top2")
    # supplementary: every pair on validation, and top-2 on pooled out-of-fold training predictions
    pairs = [(a, b) for i, a in enumerate(ranked) for b in ranked[i + 1:]]
    allp = paired_bootstrap(y_va, val_preds, pairs)
    oofb = paired_bootstrap(y_tr, oof, [top2], seed=C.SEED + 1)
    sup = boot_rows(np.asarray(y_va), val_preds, allp, "validation") + \
        boot_rows(np.asarray(y_tr), oof, oofb, "train out-of-fold")
    save_table(pd.DataFrame(sup), "q5_bootstrap_all_pairs")

    d = main[top2]; obs = rows[0]["observed_diff"]
    fig, ax = plt.subplots(figsize=(6.4, 3.2))
    ax.hist(d, bins=60, color="#257de0", edgecolor="white", linewidth=.4)
    for v, ls in ((rows[0]["ci95_lo"], "--"), (rows[0]["ci95_hi"], "--"), (obs, "-")):
        ax.axvline(v, color="#191919", ls=ls, lw=1.2)
    ax.axvline(0, color="#666666", lw=1, ls=":")
    ax.set_xlabel(f"Macro-F1({top2[0]}) − Macro-F1({top2[1]})  on resampled validation rows")
    ax.set_ylabel("bootstrap resamples")
    ax.set_title(f"B = {len(d)} paired resamples (unit: validation row); solid = observed, dashed = 95% percentile CI",
                 fontsize=8, color="#666666", loc="left")
    ax.grid(axis="y", color="#e6e6e6", lw=.6); ax.set_axisbelow(True)
    save_fig(fig, "q5_bootstrap_top2")
    return top2, rows[0]


# --------------------------------------------------------------------------- (d) multi-criteria
def criteria_raw(summ, val_tab, rob_sum):
    s = summ.set_index("model"); v = val_tab.set_index("model"); r = rob_sum.set_index("model")
    rows = []
    for n in CANDIDATES:
        rows.append({"model": n,
                     "performance": s.loc[n, "cv_macro_f1_mean"],
                     "robustness": r.loc[n, "mean_retention"],
                     "interpretability": QC.INTERPRETABILITY[n],
                     "cost": 0.5 * (np.log10(v.loc[n, "fit_s"]) + np.log10(v.loc[n, "predict_s"])),
                     "implementation_simplicity": QC.IMPLEMENTATION_SIMPLICITY[n],
                     # context columns (not scored)
                     "val_macro_f1": v.loc[n, "macro_f1"], "val_roc_auc": v.loc[n, "roc_auc"],
                     "cv_macro_f1_std": s.loc[n, "cv_macro_f1_std"],
                     "fit_s": v.loc[n, "fit_s"], "predict_s": v.loc[n, "predict_s"]})
    return pd.DataFrame(rows).set_index("model")


def normalise(raw, method="minmax"):
    out = pd.DataFrame(index=raw.index)
    for c in CRITERIA:
        x = raw[c].astype(float) if HIGHER_BETTER[c] else -raw[c].astype(float)
        if method == "minmax":
            rng = x.max() - x.min()
            out[c] = (x - x.min()) / rng if rng > 0 else 1.0
        elif method == "rank":                      # average ranks scaled to [0, 1]
            rk = x.rank(method="average")
            out[c] = (rk - 1) / (len(x) - 1)
        else:
            raise ValueError(method)
    return out


def score(norm, w):
    w = pd.Series(w, dtype=float)[CRITERIA]; w = w / w.sum()
    return norm[CRITERIA].mul(w, axis=1).sum(axis=1)


def winner(norm, w, perf):
    sc = score(norm, w)
    best = sc.max()
    tied = sc[np.isclose(sc, best, atol=1e-12)].index
    return perf.loc[tied].idxmax(), sc


def multi_criteria(summ, val_tab, rob_sum):
    raw = criteria_raw(summ, val_tab, rob_sum)
    perf = raw["performance"]
    norm = normalise(raw, "minmax")
    base_w = QC.WEIGHTS
    win, sc = winner(norm, base_w, perf)
    w = pd.Series(base_w)[CRITERIA] / sum(base_w.values())
    tab = raw[CRITERIA].copy()
    tab.columns = [f"raw_{c}" for c in CRITERIA]
    for c in CRITERIA:
        tab[f"norm_{c}"] = norm[c]
    tab["weighted_score"] = sc
    tab["rank"] = sc.rank(ascending=False, method="min").astype(int)
    tab = tab.join(raw[["val_macro_f1", "val_roc_auc", "cv_macro_f1_std", "fit_s", "predict_s"]])
    save_table(tab.reset_index().sort_values("rank"), "q5_multicriteria")
    save_table(pd.DataFrame({"criterion": CRITERIA, "weight": w.values,
                             "direction": ["higher better" if HIGHER_BETTER[c] else "lower better" for c in CRITERIA],
                             "source": ["measured: CV Macro-F1 mean (train)",
                                        "measured: mean Macro-F1 retention, missing client fields (validation)",
                                        "judgment (src/q5_criteria.py)",
                                        "measured: mean of log10 fit s and log10 predict s",
                                        "judgment (src/q5_criteria.py)"]}),
               "q5_criteria_weights")

    # ---- sensitivity
    rows = []
    def add(kind, desc, wts, method="minmax"):
        nm = norm if method == "minmax" else normalise(raw, method)
        wn, s = winner(nm, wts, perf)
        rows.append({"analysis": kind, "variation": desc, "normalisation": method, "winner": wn,
                     "winner_margin": s.sort_values(ascending=False).iloc[0] - s.sort_values(ascending=False).iloc[1],
                     **{f"w_{c}": wts[c] / sum(wts.values()) for c in CRITERIA}})
    add("base", "base weights", dict(base_w))
    add("base", "base weights", dict(base_w), "rank")
    for c in CRITERIA:
        for f in (0.0, 0.5, 1.5, 2.0):
            wts = dict(base_w); wts[c] = base_w[c] * f
            add("one-at-a-time", f"{c} x{f:g}", wts)
    add("equal", "all criteria equal", {c: 1.0 for c in CRITERIA})
    add("equal", "all criteria equal", {c: 1.0 for c in CRITERIA}, "rank")
    for c in CRITERIA:
        add("single criterion", f"only {c}", {k: float(k == c) for k in CRITERIA})
    sens = pd.DataFrame(rows)
    save_table(sens, "q5_weight_sensitivity")

    # random weights: (i) uniform on the simplex, (ii) Dirichlet centred on the base weights
    rng = np.random.default_rng(C.SEED)
    rand_rows = []
    base_vec = np.array([w[c] for c in CRITERIA])
    for label, W in (("uniform simplex (Dirichlet 1)", rng.dirichlet(np.ones(5), 10000)),
                     ("around base weights (Dirichlet 20·w)", rng.dirichlet(20 * base_vec, 10000))):
        for method in ("minmax", "rank"):
            nm = norm if method == "minmax" else normalise(raw, method)
            S = nm[CRITERIA].values @ W.T                   # models x draws
            # ties broken by performance (add a vanishing perf term)
            S = S + 1e-9 * nm["performance"].values[:, None]
            wins = pd.Series(np.array(nm.index)[S.argmax(0)]).value_counts(normalize=True)
            rand_rows.append({"weight_distribution": label, "normalisation": method, "draws": len(W),
                              **{f"win_share_{n}": float(wins.get(n, 0.0)) for n in CANDIDATES}})
    rand = pd.DataFrame(rand_rows)
    save_table(rand, "q5_weight_sensitivity_random")

    fig, ax = plt.subplots(figsize=(7.4, 2.9))
    labels = [f"{r.weight_distribution}\n[{r.normalisation}]" for r in rand.itertuples()]
    left = np.zeros(len(rand))
    for n in CANDIDATES:
        v = rand[f"win_share_{n}"].values
        ax.barh(range(len(rand)), v, left=left, color=STYLE[n][0], label=n, edgecolor="white", linewidth=2)
        for i, (l, x) in enumerate(zip(left, v)):
            if x >= .08:
                ax.text(l + x / 2, i, f"{x:.0%}", ha="center", va="center", fontsize=7, color="#191919")
        left += v
    ax.set_yticks(range(len(rand)), labels, fontsize=7); ax.invert_yaxis()
    ax.set_xlim(0, 1); ax.set_xlabel("share of 10,000 random weight vectors for which the model wins")
    ax.legend(fontsize=7, ncol=5, frameon=False, loc="lower center", bbox_to_anchor=(.45, 1.0))
    save_fig(fig, "q5_weight_sensitivity")
    return tab, win, sens, rand


# --------------------------------------------------------------------------- freeze / (e) test
def config_fingerprint(cands):
    src = (C.ROOT / "src" / "q5_criteria.py").read_text()
    payload = {"criteria_file": hashlib.sha256(src.encode()).hexdigest(),
               "candidates": {n: d for n, (_, d, _) in cands.items()},
               "q2_best": hashlib.sha256(Q2_BEST.read_bytes()).hexdigest(),
               "q4_best": hashlib.sha256(Q4_BEST.read_bytes()).hexdigest(),
               "severities_noise": SEVERITIES, "missing_rates": MISSING_RATES,
               "client_fields": CLIENT_FIELDS, "n_draws": N_DRAWS, "n_boot": N_BOOT, "seed": C.SEED}
    return payload, hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()


def final_test(cands):
    if TEST_DONE.exists():
        sys.exit(f"[Q5e] REFUSED: {TEST_DONE.name} already exists - the test partition has already been used once.")
    if not QC.CONFIRMED:
        sys.exit("[Q5e] REFUSED: src/q5_criteria.py has CONFIRMED = False. Finalise scores/weights, set it to True, "
                 "re-run without --final-test to write the freeze record, then run --final-test.")
    if not FROZEN.exists():
        sys.exit("[Q5e] REFUSED: results/q5_frozen.json missing - run without --final-test first.")
    frozen = json.loads(FROZEN.read_text())
    _, fp = config_fingerprint(cands)
    if not frozen.get("confirmed") or frozen["fingerprint"] != fp:
        sys.exit("[Q5e] REFUSED: configuration changed since the freeze record (or it was written before "
                 "CONFIRMED=True). Re-run without --final-test first.")
    X_tr, y_tr, _, _, X_te, y_te = get_bank_xy()
    print(f"[Q5e] FINAL TEST - frozen selection: {frozen['selected_model']}  (test n={len(y_te)})")
    fitted, te_tab, te_preds, _ = fit_all(cands, X_tr, y_tr, X_te, y_te)
    te_tab["selected"] = te_tab.model == frozen["selected_model"]
    cols = ["model", "selected", "accuracy", "macro_f1", "roc_auc", "pr_auc", "precision_0", "recall_0", "f1_0",
            "precision_1", "recall_1", "f1_1", "TN", "FP", "FN", "TP"]
    # descriptive only: same paired bootstrap on the test rows for the frozen top-2 pair
    a, b = frozen["top2_by_cv"]
    d = paired_bootstrap(y_te, te_preds, [(a, b)], seed=C.SEED + 2)
    save_table(pd.DataFrame(boot_rows(np.asarray(y_te), te_preds, d, "test")), "q5_test_bootstrap_top2")
    save_table(te_tab[cols], "q5_test_metrics")     # written last: its existence marks the test as used
    stamp = {"run_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"), "fingerprint": frozen["fingerprint"],
             "selected_model": frozen["selected_model"], "n_test": int(len(y_te))}
    (C.ROOT / "results" / "q5_test_log.json").write_text(json.dumps(stamp, indent=2))
    print(te_tab[cols[:8]].to_string(index=False))


# --------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--final-test", action="store_true", help="(e) one-time evaluation on the test partition")
    args = ap.parse_args()
    cands = candidates()
    if args.final_test:
        final_test(cands); return

    X_tr, y_tr, X_va, y_va, _, _ = get_bank_xy()          # test partition discarded here
    print(f"[Q5] train={len(y_tr)} val={len(y_va)}; candidates: {', '.join(cands)}")
    print("[Q5a] 5-fold CV (same CV object as Q2/Q4)")
    folds_tab, summ, oof = cross_validation(cands, X_tr, y_tr)
    plot_cv(folds_tab, summ)
    print(summ[["model", "cv_macro_f1_mean", "cv_macro_f1_std", "prior_cv_macro_f1 (Q2/Q4)", "abs_diff_vs_prior",
                "cv_roc_auc_mean"]].to_string(index=False))
    print("[Q5a] fit on train, evaluate on validation")
    fitted, val_tab, val_preds, _ = fit_all(cands, X_tr, y_tr, X_va, y_va)
    val_tab = val_tab.merge(summ[["model", "cv_macro_f1_mean", "cv_macro_f1_std"]], on="model")
    cols = ["model", "cv_macro_f1_mean", "cv_macro_f1_std", "accuracy", "macro_f1", "roc_auc", "pr_auc",
            "precision_1", "recall_1", "f1_1", "recall_0", "TN", "FP", "FN", "TP", "fit_s", "predict_s"]
    save_table(val_tab[cols], "q5_validation_metrics")
    print(val_tab[["model", "macro_f1", "roc_auc", "fit_s", "predict_s"]].to_string(index=False))
    print("[Q5b] robustness (MAIN): client-profile fields not recorded")
    agg, rob_sum = robustness(fitted, X_tr, X_va, y_va, "missing")
    plot_robustness(agg, "missing")
    print(rob_sum.to_string(index=False))
    print("[Q5b] robustness (supplementary): Gaussian noise on numeric features")
    agg_n, rob_n = robustness(fitted, X_tr, X_va, y_va, "noise")
    plot_robustness(agg_n, "noise")
    print(rob_n.to_string(index=False))
    print(f"[Q5c] paired bootstrap, B={N_BOOT}")
    top2, b = bootstrap_study(summ, y_va, val_preds, y_tr, oof)
    print(f"  {top2[0]} - {top2[1]}: observed {b['observed_diff']:+.4f}, 95% CI [{b['ci95_lo']:+.4f}, {b['ci95_hi']:+.4f}]")
    print("[Q5d] multi-criteria selection")
    mc, win, sens, rand = multi_criteria(summ, val_tab, rob_sum)
    print(mc[["weighted_score", "rank"]].sort_values("rank").to_string())
    print(rand.to_string(index=False))

    payload, fp = config_fingerprint(cands)
    FROZEN.write_text(json.dumps({
        "written_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "confirmed": bool(QC.CONFIRMED),
        "selection_rule": "highest weighted multi-criteria score (src/q5_criteria.py WEIGHTS, min-max normalisation); "
                          "ties -> higher CV Macro-F1. All candidates use threshold 0.5.",
        "selected_model": win, "top2_by_cv": list(top2), "fingerprint": fp, "inputs": payload}, indent=2))
    state = "FROZEN" if QC.CONFIRMED else "PROVISIONAL (criteria placeholders, CONFIRMED=False)"
    print(f"[Q5] selected under current weights: {win}  -> {state}; test NOT touched.")


if __name__ == "__main__":
    main()
