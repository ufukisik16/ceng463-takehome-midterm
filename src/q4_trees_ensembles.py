"""Question 4 - Decision trees, bagging and boosting (Bank Marketing).

Protocol (identical to Q2): every model is tuned with the SAME 5-fold StratifiedKFold CV (shuffled,
seed 42) on the TRAINING partition, selection metric Macro-F1. Tuned models are refitted on the full
training partition and evaluated on the validation partition. The test partition is NOT loaded here.

Representation for trees/ensembles: build_preprocessor('ordinal') (median imputation + pdays missing
indicator, no scaling, ordinal codes for categoricals) - one column per input variable, so built-in
importances are directly comparable with permutation importance. One-hot is compared in a
sensitivity sweep. Reference: the strongest non-tree classifier from Q2 by CV Macro-F1
(Categorical NB, rebuilt from results/q2_best_params.json).

All timings use single-threaded estimators (n_jobs=1) so that fit/predict costs are comparable.

Outputs (results/tables, results/figures), all prefixed q4_; best params -> results/q4_best_params.json.
"""
import json
import re
import time
import warnings

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, ClassifierMixin, clone
from sklearn.ensemble import AdaBoostClassifier, GradientBoostingClassifier, RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.metrics import f1_score, roc_auc_score
from sklearn.model_selection import GridSearchCV, cross_validate
from sklearn.naive_bayes import CategoricalNB
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.utils.class_weight import compute_sample_weight

from . import config as C
from .data import get_bank_xy
from .evaluation import fit_and_evaluate, scores_of
from .preprocess import build_categorical_nb_preprocessor, build_preprocessor
from .q2_classification import CV, SCORING, SELECT
from .utils import save_fig, save_table

warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=RuntimeWarning)

N_JOBS = -1                       # parallelism across CV folds / permutation repeats only
RF_TREES = 200
BEST_FILE = C.ROOT / "results" / "q4_best_params.json"
Q2_BEST = C.ROOT / "results" / "q2_best_params.json"
MACRO = ["emp.var.rate", "cons.price.idx", "cons.conf.idx", "euribor3m", "nr.employed"]
TREE_MODELS = ["Decision Tree", "Random Forest", "AdaBoost", "Gradient Boosting"]


class WeightedClassifier(ClassifierMixin, BaseEstimator):
    """Class-balanced sample weights for estimators without a class_weight argument (AdaBoost,
    GradientBoosting). Weights are computed from the labels passed to fit() only (training data /
    training folds); prediction is unaffected."""

    def __init__(self, estimator=None, class_weight=None):
        self.estimator, self.class_weight = estimator, class_weight

    def fit(self, X, y):
        sw = compute_sample_weight(self.class_weight, y) if self.class_weight else None
        self.estimator_ = clone(self.estimator).fit(X, y, sample_weight=sw)
        self.classes_ = self.estimator_.classes_
        return self

    def predict(self, X):
        return self.estimator_.predict(X)

    def predict_proba(self, X):
        return self.estimator_.predict_proba(X)

    def staged_predict_proba(self, X):
        return self.estimator_.staged_predict_proba(X)

    @property
    def feature_importances_(self):
        return self.estimator_.feature_importances_


# --------------------------------------------------------------------------- model definitions
def base_pipelines(encoding: str = "ordinal"):
    """Un-tuned pipelines; Q5 can rebuild the finalized models with set_params(**q4 best params)."""
    pre = lambda: build_preprocessor(encoding)  # noqa: E731
    return {
        "Decision Tree": Pipeline([("pre", pre()), ("clf", DecisionTreeClassifier(random_state=C.SEED))]),
        "Random Forest": Pipeline([("pre", pre()), ("clf", RandomForestClassifier(
            n_estimators=RF_TREES, n_jobs=1, random_state=C.SEED))]),
        "AdaBoost": Pipeline([("pre", pre()), ("clf", WeightedClassifier(AdaBoostClassifier(
            estimator=DecisionTreeClassifier(max_depth=1), random_state=C.SEED)))]),
        "Gradient Boosting": Pipeline([("pre", pre()), ("clf", WeightedClassifier(
            GradientBoostingClassifier(random_state=C.SEED)))]),
    }


def search_spaces():
    p = base_pipelines()
    return {
        "Decision Tree": (p["Decision Tree"], {
            "clf__criterion": ["gini", "entropy"],
            "clf__max_depth": [4, 6, 8, 10, 14, None],
            "clf__min_samples_leaf": [1, 20, 100],
            "clf__ccp_alpha": [0.0, 1e-4, 5e-4],                 # further complexity control
            "clf__class_weight": [None, "balanced"]}),
        "Random Forest": (p["Random Forest"], {
            "clf__max_depth": [8, 16, None],
            "clf__max_features": ["sqrt", 0.5],
            "clf__min_samples_leaf": [1, 5],
            "clf__class_weight": [None, "balanced_subsample"]}),
        "AdaBoost": (p["AdaBoost"], {
            "clf__estimator__n_estimators": [100, 300],
            "clf__estimator__learning_rate": [0.1, 0.5, 1.0],
            "clf__estimator__estimator__max_depth": [1, 2],
            "clf__class_weight": [None, "balanced"]}),
        "Gradient Boosting": (p["Gradient Boosting"], {
            "clf__estimator__n_estimators": [100, 300],
            "clf__estimator__learning_rate": [0.05, 0.1, 0.3],
            "clf__estimator__max_depth": [2, 4],
            "clf__class_weight": [None, "balanced"]}),
    }


def nb_reference():
    """Q2 finalized non-tree model (best CV Macro-F1): Categorical NB, rebuilt from Q2's saved params."""
    s = json.loads(Q2_BEST.read_text())["Naive Bayes"]["params"]
    assert "CategoricalNB" in s, f"Q2 best NB is not CategoricalNB: {s}"
    n_bins = int(re.search(r"n_bins=(\d+)", s).group(1))
    alpha = float(re.search(r"alpha=([\d.]+)", s).group(1))
    return (Pipeline([("pre", build_categorical_nb_preprocessor(n_bins=n_bins)),
                      ("clf", CategoricalNB(alpha=alpha))]), f"n_bins={n_bins}, alpha={alpha:g}")


def short(k: str) -> str:
    return (k.replace("clf__estimator__estimator__", "base_").replace("clf__estimator__", "")
            .replace("clf__", ""))


def param_str(params: dict) -> str:
    return ", ".join(f"{short(k)}={v}" for k, v in params.items())


def feature_names(pipe):
    return list(pipe.named_steps["pre"].named_steps["ct"].get_feature_names_out())


def mf1(y, p):
    return f1_score(y, p, average="macro")


# --------------------------------------------------------------------------- (a) tuning
def tune(X_tr, y_tr):
    searches, rows, best = {}, [], []
    for name, (pipe, grid) in search_spaces().items():
        gs = GridSearchCV(pipe, grid, scoring=SCORING, refit=SELECT, cv=CV, n_jobs=N_JOBS,
                          return_train_score=True)
        t0 = time.perf_counter(); gs.fit(X_tr, y_tr); t = time.perf_counter() - t0
        searches[name] = gs
        r, b = gs.cv_results_, gs.best_index_
        for i, p in enumerate(r["params"]):
            rows.append({"model": name, "params": param_str(p),
                         **{f"cv_{m}_mean": r[f"mean_test_{m}"][i] for m in SCORING},
                         f"cv_{SELECT}_std": r[f"std_test_{SELECT}"][i],
                         f"train_{SELECT}_mean": r[f"mean_train_{SELECT}"][i],
                         "mean_fit_s": r["mean_fit_time"][i], "rank": r[f"rank_test_{SELECT}"][i]})
        best.append({"model": name, "params": param_str(gs.best_params_), "n_configs": len(r["params"]),
                     f"cv_{SELECT}_mean": gs.best_score_, f"cv_{SELECT}_std": r[f"std_test_{SELECT}"][b],
                     "cv_roc_auc_mean": r["mean_test_roc_auc"][b], "cv_pr_auc_mean": r["mean_test_pr_auc"][b],
                     f"train_{SELECT}_mean": r[f"mean_train_{SELECT}"][b], "search_s": t})
        print(f"  {name:18s} best CV Macro-F1={gs.best_score_:.4f}  [{param_str(gs.best_params_)}]  ({t:.0f}s)")
    save_table(pd.DataFrame(rows).sort_values(["model", "rank"]), "q4_cv_grid_results")
    save_table(pd.DataFrame(best), "q4_best_configurations")
    return searches


# --------------------------------------------------------------------------- (b) single tree
def tree_criterion(searches, X_tr, y_tr, X_va, y_va):
    """Best configuration per split criterion (from the same CV grid), then validation."""
    gs = searches["Decision Tree"]
    res = pd.DataFrame(gs.cv_results_)
    rows = []
    for crit in ["gini", "entropy"]:
        sub = res[res.param_clf__criterion == crit]
        i = sub[f"mean_test_{SELECT}"].idxmax()
        params = res.loc[i, "params"]
        m = clone(gs.best_estimator_).set_params(**params).fit(X_tr, y_tr)
        rows.append({"criterion": crit, "best_params": param_str({k: v for k, v in params.items()
                                                                 if k != "clf__criterion"}),
                     "cv_macro_f1": res.loc[i, f"mean_test_{SELECT}"], "cv_macro_f1_std": res.loc[i, f"std_test_{SELECT}"],
                     "cv_train_macro_f1": res.loc[i, f"mean_train_{SELECT}"],
                     "val_macro_f1": mf1(y_va, m.predict(X_va)),
                     "val_roc_auc": roc_auc_score(y_va, scores_of(m, X_va)),
                     "n_leaves": m.named_steps["clf"].get_n_leaves(), "depth": m.named_steps["clf"].get_depth()})
    return save_table(pd.DataFrame(rows), "q4_tree_criterion")


def tree_complexity(searches, X_tr, y_tr, X_va, y_va):
    """One-at-a-time sweeps around the tuned tree: max_depth (both criteria), min_samples_leaf, ccp_alpha."""
    best = searches["Decision Tree"].best_estimator_
    sweeps = [("max_depth", list(range(1, 21)) + [None], ["gini", "entropy"]),
              ("min_samples_leaf", [1, 2, 5, 10, 20, 50, 100, 200, 500, 1000], [None]),
              ("ccp_alpha", [0.0, 1e-5, 3e-5, 1e-4, 3e-4, 1e-3, 3e-3, 1e-2], [None])]
    rows = []
    for param, values, crits in sweeps:
        for crit in crits:
            for v in values:
                m = clone(best).set_params(**{f"clf__{param}": v})
                if crit:
                    m.set_params(clf__criterion=crit)
                cv = cross_validate(m, X_tr, y_tr, cv=CV, scoring="f1_macro", return_train_score=True, n_jobs=N_JOBS)
                m.fit(X_tr, y_tr)
                rows.append({"param": param, "criterion": m.named_steps["clf"].criterion,
                             "value": "None" if v is None else v,
                             "n_leaves": m.named_steps["clf"].get_n_leaves(),
                             "train_macro_f1": mf1(y_tr, m.predict(X_tr)), "val_macro_f1": mf1(y_va, m.predict(X_va)),
                             "cv_macro_f1": cv["test_score"].mean(), "cv_macro_f1_std": cv["test_score"].std(),
                             "cv_train_macro_f1": cv["train_score"].mean()})
    tab = save_table(pd.DataFrame(rows), "q4_tree_complexity")
    bp = {short(k): v for k, v in searches["Decision Tree"].best_params_.items()}
    fig, ax = plt.subplots(1, 3, figsize=(15, 3.8), sharey=True)
    for a, param in zip(ax, ["max_depth", "min_samples_leaf", "ccp_alpha"]):
        g0 = tab[tab.param == param]
        for crit, g in g0.groupby("criterion", sort=False):
            x = np.arange(len(g)) if param == "max_depth" else g.value.astype(float).replace(0, np.nan)
            lab = f" ({crit})" if param == "max_depth" else ""
            a.plot(x, g.train_macro_f1, "o-", ms=3, label=f"training{lab}")
            a.plot(x, g.val_macro_f1, "s-", ms=3, label=f"validation{lab}")
            if param != "max_depth" or crit == bp["criterion"]:
                a.fill_between(x, g.cv_macro_f1 - g.cv_macro_f1_std, g.cv_macro_f1 + g.cv_macro_f1_std,
                               color="gray", alpha=.2, label=f"CV mean±std{lab}")
        if param == "max_depth":
            a.set_xticks(np.arange(len(g)), [str(v) for v in g.value], fontsize=7)
        else:
            a.set_xscale("log")
        a.set_xlabel(param + (" (0 not shown on log axis)" if param == "ccp_alpha" else ""))
        a.set_title(f"sweep {param}", fontsize=9)
        a.legend(fontsize=6)
    ax[0].set_ylabel("Macro-F1")
    fig.suptitle(f"Decision tree complexity (other params at tuned values: {param_str(searches['Decision Tree'].best_params_)})",
                 fontsize=9)
    fig.tight_layout()
    save_fig(fig, "q4_tree_complexity")
    return tab


def small_tree(searches, X_tr, y_tr, X_va, y_va, depth=3):
    """A depth-3 tree (tuned criterion / class weighting) for visualisation and decision paths.
    Ordinal split thresholds on categoricals are translated back into category sets."""
    bp = searches["Decision Tree"].best_params_
    pipe = Pipeline([("pre", build_preprocessor("ordinal")), ("clf", DecisionTreeClassifier(
        max_depth=depth, criterion=bp["clf__criterion"], class_weight=bp["clf__class_weight"],
        random_state=C.SEED))]).fit(X_tr, y_tr)
    pre, clf = pipe.named_steps["pre"], pipe.named_steps["clf"]
    ct = pre.named_steps["ct"]
    names = feature_names(pipe)
    cats = dict(zip(C.BANK_CATEGORICAL, ct.named_transformers_["cat"].categories_))
    t = clf.tree_

    def cond(f, thr, left):
        n = names[f]
        if n in cats:
            lv = list(cats[n]); k = int(np.floor(thr))
            return f"{n} in {{{', '.join(map(str, lv[:k + 1] if left else lv[k + 1:]))}}}"
        if n == "missingindicator_pdays":
            return "previously contacted (pdays != 999)" if left else "never contacted before (pdays = 999)"
        return f"{n} {'<=' if left else '>'} {thr:.4g}"

    leaves = {}

    def rec(node, path):
        if t.children_left[node] == -1:
            leaves[node] = path
            return
        rec(t.children_left[node], path + [cond(t.feature[node], t.threshold[node], True)])
        rec(t.children_right[node], path + [cond(t.feature[node], t.threshold[node], False)])

    rec(0, [])
    lt, lv_ = clf.apply(pre.transform(X_tr)), clf.apply(pre.transform(X_va))
    ytr, yva = np.asarray(y_tr), np.asarray(y_va)
    rows = []
    for k, (leaf, path) in enumerate(leaves.items(), 1):
        m, mv = lt == leaf, lv_ == leaf
        rows.append({"leaf": k, "decision_path": " AND ".join(path),
                     "predicted": "yes" if clf.classes_[np.argmax(t.value[leaf])] == 1 else "no",
                     "n_train": int(m.sum()), "train_yes_rate": ytr[m].mean() if m.any() else np.nan,
                     "n_val": int(mv.sum()), "val_yes_rate": yva[mv].mean() if mv.any() else np.nan})
    tab = save_table(pd.DataFrame(rows), "q4_small_tree_paths", float_format="%.3f")
    save_table(pd.DataFrame([{"depth": depth, "criterion": clf.criterion, "class_weight": str(clf.class_weight),
                              "n_leaves": clf.get_n_leaves(),
                              "train_macro_f1": mf1(y_tr, pipe.predict(X_tr)),
                              "val_macro_f1": mf1(y_va, pipe.predict(X_va)),
                              "val_roc_auc": roc_auc_score(y_va, scores_of(pipe, X_va))}]),
               "q4_small_tree_summary")
    fig, ax = plt.subplots(figsize=(20, 8))
    plot_tree(clf, feature_names=names, class_names=["no", "yes"], filled=True, impurity=True,
              proportion=True, rounded=True, fontsize=8, ax=ax)
    ax.set_title(f"Depth-{depth} tree ({clf.criterion}, class_weight={clf.class_weight}); categorical "
                 "thresholds are ordinal codes - see q4_small_tree_paths for the category sets", fontsize=10)
    save_fig(fig, "q4_small_tree")
    return tab


# --------------------------------------------------------------------------- (c) random forest
def rf_sweeps(searches, X_tr, y_tr, X_va, y_va):
    best = searches["Random Forest"].best_estimator_
    rows = []
    # number of trees (warm start: trees are added, earlier trees unchanged)
    m = clone(best).set_params(clf__warm_start=True, clf__oob_score=True)
    pre = m.named_steps["pre"].fit(X_tr, y_tr)
    Ztr, Zva = pre.transform(X_tr), pre.transform(X_va)
    rf = m.named_steps["clf"]
    for n in [1, 5, 10, 25, 50, 100, 200, 400, 800]:
        rf.set_params(n_estimators=n, oob_score=n >= 25)
        rf.fit(Ztr, y_tr)
        oob = (mf1(y_tr, (rf.oob_decision_function_[:, 1] >= .5).astype(int))
               if n >= 25 and not np.isnan(rf.oob_decision_function_).any() else np.nan)
        rows.append({"sweep": "n_estimators", "value": n, "train_macro_f1": mf1(y_tr, rf.predict(Ztr)),
                     "val_macro_f1": mf1(y_va, rf.predict(Zva)), "oob_macro_f1": oob,
                     "val_roc_auc": roc_auc_score(y_va, rf.predict_proba(Zva)[:, 1])})
    # max_depth
    for d in [2, 4, 6, 8, 10, 12, 16, 20, None]:
        m = clone(best).set_params(clf__max_depth=d).fit(X_tr, y_tr)
        rows.append({"sweep": "max_depth", "value": "None" if d is None else d,
                     "train_macro_f1": mf1(y_tr, m.predict(X_tr)), "val_macro_f1": mf1(y_va, m.predict(X_va)),
                     "val_roc_auc": roc_auc_score(y_va, scores_of(m, X_va))})
    # max_features: ensemble vs individual trees and between-tree correlation on validation
    n_feat = Ztr.shape[1]
    for mf in [1, 2, 3, "sqrt", 6, 0.5, 0.75, 1.0]:
        m = clone(best).set_params(clf__max_features=mf).fit(X_tr, y_tr)
        trees = m.named_steps["clf"].estimators_
        P = np.array([tr.predict_proba(Zva)[:, 1] for tr in trees[:60]])
        cm = np.corrcoef(P)
        k = mf if isinstance(mf, int) else (int(np.sqrt(n_feat)) if mf == "sqrt" else max(1, int(mf * n_feat)))
        rows.append({"sweep": "max_features", "value": f"{mf} ({k} of {n_feat})",
                     "train_macro_f1": mf1(y_tr, m.predict(X_tr)), "val_macro_f1": mf1(y_va, m.predict(X_va)),
                     "val_roc_auc": roc_auc_score(y_va, scores_of(m, X_va)),
                     "mean_single_tree_val_macro_f1": np.mean([mf1(y_va, (p >= .5).astype(int)) for p in P]),
                     "mean_single_tree_val_roc_auc": np.mean([roc_auc_score(y_va, p) for p in P]),
                     "mean_pairwise_tree_corr": np.nanmean(cm[np.triu_indices_from(cm, 1)])})
    tab = save_table(pd.DataFrame(rows), "q4_rf_sweeps", float_format="%.4f")

    fig, ax = plt.subplots(1, 3, figsize=(15, 3.8))
    g = tab[tab.sweep == "n_estimators"]
    ax[0].plot(g.value, g.train_macro_f1, "o-", label="training")
    ax[0].plot(g.value, g.val_macro_f1, "s-", label="validation")
    ax[0].plot(g.value, g.oob_macro_f1, "^--", label="out-of-bag (train)")
    ax[0].set_xscale("log"); ax[0].set_xlabel("n_estimators"); ax[0].set_ylabel("Macro-F1"); ax[0].legend(fontsize=7)
    g = tab[tab.sweep == "max_depth"]
    x = np.arange(len(g))
    ax[1].plot(x, g.train_macro_f1, "o-", label="training"); ax[1].plot(x, g.val_macro_f1, "s-", label="validation")
    ax[1].set_xticks(x, g.value.astype(str)); ax[1].set_xlabel("max_depth"); ax[1].legend(fontsize=7)
    g = tab[tab.sweep == "max_features"]
    x = np.arange(len(g))
    ax[2].plot(x, g.val_macro_f1, "s-", label="forest, validation")
    ax[2].plot(x, g.mean_single_tree_val_macro_f1, "d:", label="mean single tree, validation")
    ax[2].set_xticks(x, g.value, rotation=35, ha="right", fontsize=7); ax[2].set_xlabel("max_features")
    a2 = ax[2].twinx()
    a2.plot(x, g.mean_pairwise_tree_corr, "x--", c="tab:red", label="mean pairwise tree correlation")
    a2.set_ylabel("tree correlation", color="tab:red")
    h1, l1 = ax[2].get_legend_handles_labels(); h2, l2 = a2.get_legend_handles_labels()
    ax[2].legend(h1 + h2, l1 + l2, fontsize=7, loc="lower right")
    fig.suptitle(f"Random forest sweeps (others at tuned values: {param_str(searches['Random Forest'].best_params_)})",
                 fontsize=9)
    fig.tight_layout()
    save_fig(fig, "q4_rf_sweeps")
    return tab


# --------------------------------------------------------------------------- (d) boosting curves
def boosting_curves(searches, rf_tab, X_tr, y_tr, X_va, y_va, n_max=500,
                    lrs=(0.05, 0.1, 0.3, 1.0)):
    stages = sorted(set([1, 2, 5] + list(range(10, n_max + 1, 10))))
    rows = []
    for name in ["AdaBoost", "Gradient Boosting"]:
        for lr in lrs:
            m = clone(searches[name].best_estimator_).set_params(
                clf__estimator__n_estimators=n_max, clf__estimator__learning_rate=lr).fit(X_tr, y_tr)
            pre, wc = m.named_steps["pre"], m.named_steps["clf"]
            Ztr, Zva = pre.transform(X_tr), pre.transform(X_va)
            tr_f = {i: mf1(y_tr, (p[:, 1] >= .5).astype(int))
                    for i, p in enumerate(wc.staged_predict_proba(Ztr), 1) if i in stages}
            for i, p in enumerate(wc.staged_predict_proba(Zva), 1):
                if i in stages:
                    rows.append({"model": name, "learning_rate": lr, "n_estimators": i,
                                 "train_macro_f1": tr_f.get(i, np.nan),
                                 "val_macro_f1": mf1(y_va, (p[:, 1] >= .5).astype(int)),
                                 "val_roc_auc": roc_auc_score(y_va, p[:, 1])})
            print(f"    {name} lr={lr}: done")
    tab = save_table(pd.DataFrame(rows), "q4_boosting_curves", float_format="%.4f")
    fig, ax = plt.subplots(1, 3, figsize=(15, 3.9), sharey=True)
    for a, name in zip(ax, ["AdaBoost", "Gradient Boosting"]):
        bp = searches[name].best_params_
        for j, (lr, g) in enumerate(tab[tab.model == name].groupby("learning_rate")):
            c = plt.cm.viridis(j / (len(lrs) - 1))
            a.plot(g.n_estimators, g.val_macro_f1, "-", c=c, label=f"lr={lr} validation")
            a.plot(g.n_estimators, g.train_macro_f1, ":", c=c, label=f"lr={lr} training")
        a.set_xscale("log"); a.set_xlabel("n_estimators (boosting stages)")
        a.set_title(f"{name} [{param_str({k: v for k, v in bp.items() if 'learning_rate' not in k and 'n_estimators' not in k})}]",
                    fontsize=8)
        a.legend(fontsize=6, ncol=2)
    g = rf_tab[rf_tab.sweep == "n_estimators"]
    ax[2].plot(g.value, g.val_macro_f1, "s-", label="validation"); ax[2].plot(g.value, g.train_macro_f1, "o:", label="training")
    ax[2].set_xscale("log"); ax[2].set_xlabel("n_estimators (bagged trees)"); ax[2].set_title("Random Forest (reference)", fontsize=8)
    ax[2].legend(fontsize=7)
    ax[0].set_ylabel("Macro-F1 (threshold 0.5)")
    fig.tight_layout()
    save_fig(fig, "q4_boosting_curves")
    return tab


# --------------------------------------------------------------------------- (e) comparison
def compare(searches, nb, nb_desc, X_tr, y_tr, X_va, y_va):
    models = {"Categorical NB (Q2 reference)": (nb, nb_desc)}
    models.update({n: (searches[n].best_estimator_, param_str(searches[n].best_params_)) for n in TREE_MODELS})
    rows = []
    for name, (est, desc) in models.items():
        if name in searches:
            r, b = searches[name].cv_results_, searches[name].best_index_
            cv_m, cv_s = r[f"mean_test_{SELECT}"][b], r[f"std_test_{SELECT}"][b]
        else:
            cv = cross_validate(clone(est), X_tr, y_tr, cv=CV, scoring="f1_macro", n_jobs=N_JOBS)
            cv_m, cv_s = cv["test_score"].mean(), cv["test_score"].std()
        m, pred, score = fit_and_evaluate(name, clone(est), X_tr, y_tr, X_va, y_va)
        rows.append({**m, "params": desc, "cv_macro_f1_mean": cv_m, "cv_macro_f1_std": cv_s,
                     "predict_ms_per_1k": 1000 * m["predict_s"] / len(y_va) * 1000})
    tab = pd.DataFrame(rows)
    cols = ["model", "params", "cv_macro_f1_mean", "cv_macro_f1_std", "accuracy", "macro_f1", "roc_auc", "pr_auc",
            "precision_1", "recall_1", "f1_1", "recall_0", "fit_s", "predict_s", "predict_ms_per_1k"]
    tab = save_table(tab[cols], "q4_model_comparison")
    fig, ax = plt.subplots(1, 2, figsize=(11, 3.6))
    y = np.arange(len(tab))[::-1]
    ax[0].barh(y - .2, tab.cv_macro_f1_mean, .4, xerr=tab.cv_macro_f1_std, label="5-fold CV (train)")
    ax[0].barh(y + .2, tab.macro_f1, .4, label="validation")
    ax[0].set_yticks(y, tab.model, fontsize=8); ax[0].set_xlim(.5, max(tab.macro_f1.max(), tab.cv_macro_f1_mean.max()) + .03)
    ax[0].set_xlabel("Macro-F1"); ax[0].legend(fontsize=7)
    ax[1].barh(y - .2, tab.fit_s, .4, label="fit (full train)")
    ax[1].barh(y + .2, tab.predict_s, .4, label="predict (validation)")
    ax[1].set_xscale("log"); ax[1].set_yticks(y, [""] * len(y)); ax[1].set_xlabel("seconds (single-threaded, log)")
    ax[1].legend(fontsize=7)
    fig.tight_layout()
    save_fig(fig, "q4_model_comparison")
    return tab


def raw_importance(pipe):
    """Built-in importance per ORIGINAL input column (pdays missing indicator folded into pdays)."""
    imp = pd.Series(pipe.named_steps["clf"].feature_importances_, index=feature_names(pipe))
    ind = imp.pop("missingindicator_pdays") if "missingindicator_pdays" in imp else 0.0
    imp["pdays"] = imp.get("pdays", 0.0) + ind
    return imp


def feature_importance(searches, nb, X_va, y_va, n_repeats=10):
    models = {n: searches[n].best_estimator_ for n in TREE_MODELS}
    models["Categorical NB (Q2 reference)"] = nb
    rows = []
    for name, m in models.items():
        perm = {}
        for sc in ["f1_macro", "roc_auc"]:
            r = permutation_importance(m, X_va, y_va, scoring=sc, n_repeats=n_repeats,
                                       random_state=C.SEED, n_jobs=N_JOBS)
            perm[sc] = (pd.Series(r.importances_mean, index=X_va.columns), pd.Series(r.importances_std, index=X_va.columns))
        imp = raw_importance(m) if name in TREE_MODELS else pd.Series(np.nan, index=X_va.columns)
        for f in X_va.columns:
            rows.append({"model": name, "feature": f, "impurity_importance": imp[f],
                         "perm_macro_f1_mean": perm["f1_macro"][0][f], "perm_macro_f1_std": perm["f1_macro"][1][f],
                         "perm_roc_auc_mean": perm["roc_auc"][0][f], "perm_roc_auc_std": perm["roc_auc"][1][f]})
        print(f"    permutation importance: {name}")
    tab = pd.DataFrame(rows)
    for c in ["impurity_importance", "perm_macro_f1_mean", "perm_roc_auc_mean"]:
        tab[c.replace("_mean", "") + "_rank"] = tab.groupby("model")[c].rank(ascending=False)
    tab = save_table(tab, "q4_feature_importance")

    fig, ax = plt.subplots(1, 4, figsize=(18, 5.2), sharey=True)
    order = (tab[tab.model == "Random Forest"].sort_values("perm_roc_auc_mean").feature.tolist())
    yy = np.arange(len(order))
    for a, name in zip(ax, TREE_MODELS):
        g = tab[tab.model == name].set_index("feature").loc[order]
        a.barh(yy + .27, g.impurity_importance / g.impurity_importance.sum(), .27, label="impurity (normalised)")
        a.barh(yy, g.perm_roc_auc_mean, .27, xerr=g.perm_roc_auc_std, label="permutation, ROC-AUC drop")
        a.barh(yy - .27, g.perm_macro_f1_mean, .27, xerr=g.perm_macro_f1_std, label="permutation, Macro-F1 drop")
        a.axvline(0, c="k", lw=.5); a.set_title(name, fontsize=9)
    ax[0].set_yticks(yy, order, fontsize=8); ax[0].legend(fontsize=7, loc="lower right")
    fig.suptitle("Built-in (training) vs permutation (validation, 10 repeats) importance")
    fig.tight_layout()
    save_fig(fig, "q4_feature_importance")
    return tab


def importance_pitfalls(searches, X_tr, y_tr, X_va, y_va, n_repeats=10):
    """Evidence for two ways importance can mislead:
    (1) correlated macro-economic predictors: permuting each alone vs permuting the group jointly;
    (2) impurity bias: pure-noise columns (continuous; 50-level categorical) added to the inputs."""
    rng = np.random.default_rng(C.SEED)
    rows = []
    corr = X_tr[MACRO].corr().abs()
    save_table(corr.reset_index().rename(columns={"index": "feature"}), "q4_macro_correlation", float_format="%.3f")
    # (1) grouped vs individual permutation on validation (ROC-AUC drop)
    for name in ["Random Forest", "Gradient Boosting"]:
        m = searches[name].best_estimator_
        base = roc_auc_score(y_va, scores_of(m, X_va))
        drops = {f: [] for f in MACRO + ["GROUP: all 5 jointly"]}
        for _ in range(n_repeats):
            for f in MACRO:
                Xp = X_va.copy(); Xp[f] = rng.permutation(Xp[f].values)
                drops[f].append(base - roc_auc_score(y_va, scores_of(m, Xp)))
            Xp = X_va.copy(); idx = rng.permutation(len(Xp))
            Xp[MACRO] = X_va[MACRO].values[idx]                 # same row permutation for the group
            drops["GROUP: all 5 jointly"].append(base - roc_auc_score(y_va, scores_of(m, Xp)))
        for f, d in drops.items():
            rows.append({"experiment": "correlated group", "model": name, "feature": f,
                         "perm_roc_auc_drop_mean": np.mean(d), "perm_roc_auc_drop_std": np.std(d),
                         "impurity_importance": np.nan})
        rows.append({"experiment": "correlated group", "model": name, "feature": "SUM of individual drops",
                     "perm_roc_auc_drop_mean": sum(np.mean(drops[f]) for f in MACRO),
                     "perm_roc_auc_drop_std": np.nan, "impurity_importance": np.nan})
    # (2) noise columns
    def add_noise(X, r):
        return X.assign(noise_continuous=r.uniform(size=len(X)),
                        noise_categorical_50=r.integers(0, 50, len(X)).astype(str))
    r_tr, r_va = np.random.default_rng(C.SEED + 1), np.random.default_rng(C.SEED + 2)
    Xn_tr, Xn_va = add_noise(X_tr, r_tr), add_noise(X_va, r_va)
    num = C.BANK_NUMERIC + ["noise_continuous"]
    cat = C.BANK_CATEGORICAL + ["noise_categorical_50"]
    for name in ["Random Forest", "Gradient Boosting"]:
        m = clone(searches[name].best_estimator_)
        m.steps[0] = ("pre", build_preprocessor("ordinal", numeric=num, categorical=cat))
        m.fit(Xn_tr, y_tr)
        imp = raw_importance(m)
        pr = permutation_importance(m, Xn_va, y_va, scoring="roc_auc", n_repeats=n_repeats,
                                    random_state=C.SEED, n_jobs=N_JOBS)
        perm = pd.Series(pr.importances_mean, index=Xn_va.columns)
        perm_sd = pd.Series(pr.importances_std, index=Xn_va.columns)
        imp_rank, perm_rank = imp.rank(ascending=False), perm.rank(ascending=False)
        real_top3 = [f for f in imp.sort_values(ascending=False).index if not f.startswith("noise_")][:3]
        for f in ["noise_continuous", "noise_categorical_50"] + real_top3:
            rows.append({"experiment": "noise columns added", "model": name, "feature": f,
                         "perm_roc_auc_drop_mean": perm[f], "perm_roc_auc_drop_std": perm_sd[f],
                         "impurity_importance": imp[f], "impurity_rank": int(imp_rank[f]),
                         "perm_rank": int(perm_rank[f]), "n_features": len(imp),
                         "val_roc_auc_with_noise": roc_auc_score(y_va, scores_of(m, Xn_va))})
    return save_table(pd.DataFrame(rows), "q4_importance_pitfalls", float_format="%.4f")


# --------------------------------------------------------------------------- sensitivity sweeps
def sensitivity(searches, X_tr, y_tr, X_va, y_va, seeds=(0, 1, 2, 3, 4)):
    """(S1) encoding: ordinal vs one-hot; (S2) model random seed; (S3) class weighting on/off.
    Each changes ONE thing relative to the tuned configuration."""
    rows = []

    def ev(sweep, name, setting, m, cv=False):
        r = {"sweep": sweep, "model": name, "setting": setting}
        if cv:
            c = cross_validate(clone(m), X_tr, y_tr, cv=CV, scoring="f1_macro", n_jobs=N_JOBS)
            r.update(cv_macro_f1=c["test_score"].mean(), cv_macro_f1_std=c["test_score"].std())
        t0 = time.perf_counter(); m.fit(X_tr, y_tr); r["fit_s"] = time.perf_counter() - t0
        p = m.predict(X_va)
        r.update(val_macro_f1=mf1(y_va, p), val_recall_1=float(np.mean(p[np.asarray(y_va) == 1])),
                 val_roc_auc=roc_auc_score(y_va, scores_of(m, X_va)))
        rows.append(r)

    for name in TREE_MODELS:
        best = searches[name].best_estimator_
        for enc in ["ordinal", "tree"]:
            m = clone(best); m.steps[0] = ("pre", build_preprocessor(enc))
            ev("S1 encoding", name, "ordinal codes" if enc == "ordinal" else "one-hot", m, cv=True)
        key = "clf__estimator__random_state" if name in ("AdaBoost", "Gradient Boosting") else "clf__random_state"
        for s in seeds + (C.SEED,):
            ev("S2 model seed", name, f"seed={s}", clone(best).set_params(**{key: s}))
        cw = "clf__class_weight"
        on = "balanced_subsample" if name == "Random Forest" else "balanced"
        for v in [None, on]:
            ev("S3 class weighting", name, f"class_weight={v}", clone(best).set_params(**{cw: v}), cv=True)
        print(f"    sensitivity: {name}")
    tab = save_table(pd.DataFrame(rows), "q4_sensitivity")
    seed = tab[tab.sweep == "S2 model seed"].groupby("model", sort=False).val_macro_f1.agg(["mean", "std", "min", "max"])
    save_table(seed.reset_index(), "q4_sensitivity_seed_summary")

    fig, ax = plt.subplots(1, 3, figsize=(15, 3.6), sharey=True)
    x = np.arange(len(TREE_MODELS))
    for a, sw in zip([ax[0], ax[2]], ["S1 encoding", "S3 class weighting"]):
        g = tab[tab.sweep == sw].copy()
        if sw.startswith("S3"):
            g["setting"] = np.where(g.setting.str.endswith("None"), "class_weight=None", "class-balanced weights")
        sets = g.setting.unique()
        for j, s in enumerate(sets):
            gg = g[g.setting == s].set_index("model").loc[TREE_MODELS]
            a.bar(x + (j - .5) * .38, gg.val_macro_f1, .38, label=s)
        a.set_xticks(x, TREE_MODELS, rotation=15, fontsize=8); a.set_title(sw, fontsize=9); a.legend(fontsize=7)
    ax[1].errorbar(x, seed.loc[TREE_MODELS, "mean"], yerr=seed.loc[TREE_MODELS, "std"], fmt="o", capsize=4)
    ax[1].scatter(np.repeat(x, len(seeds) + 1), tab[tab.sweep == "S2 model seed"].set_index("model").loc[TREE_MODELS].val_macro_f1,
                  s=8, c="gray", alpha=.6)
    ax[1].set_xticks(x, TREE_MODELS, rotation=15, fontsize=8); ax[1].set_title("S2 model seed (validation)", fontsize=9)
    ax[0].set_ylabel("validation Macro-F1")
    lo = tab.val_macro_f1.min()
    ax[0].set_ylim(max(0, lo - .05), tab.val_macro_f1.max() + .02)
    fig.tight_layout()
    save_fig(fig, "q4_sensitivity")
    return tab


def jsonable(v):
    return v if isinstance(v, (str, int, float, bool, type(None))) else str(v)


def main():
    X_tr, y_tr, X_va, y_va, _, _ = get_bank_xy()          # test partition discarded here
    print(f"[Q4] train={len(y_tr)} val={len(y_va)}")
    nb, nb_desc = nb_reference()
    print(f"[Q4a] tuning (5-fold stratified CV on train, select by Macro-F1); reference NB: {nb_desc}")
    searches = tune(X_tr, y_tr)
    BEST_FILE.write_text(json.dumps({n: {"params": {k: jsonable(v) for k, v in g.best_params_.items()},
                                         "params_str": param_str(g.best_params_),
                                         "cv_macro_f1": g.best_score_,
                                         "encoding": "ordinal"} for n, g in searches.items()}, indent=2))
    print("[Q4b] single tree")
    print(tree_criterion(searches, X_tr, y_tr, X_va, y_va).to_string(index=False))
    tree_complexity(searches, X_tr, y_tr, X_va, y_va)
    small_tree(searches, X_tr, y_tr, X_va, y_va)
    print("[Q4c] random forest sweeps")
    rf_tab = rf_sweeps(searches, X_tr, y_tr, X_va, y_va)
    print("[Q4d] boosting curves")
    boosting_curves(searches, rf_tab, X_tr, y_tr, X_va, y_va)
    print("[Q4e] comparison, importance")
    comp = compare(searches, nb, nb_desc, X_tr, y_tr, X_va, y_va)
    print(comp[["model", "cv_macro_f1_mean", "accuracy", "macro_f1", "roc_auc", "fit_s", "predict_s"]].to_string(index=False))
    feature_importance(searches, clone(nb).fit(X_tr, y_tr), X_va, y_va)
    importance_pitfalls(searches, X_tr, y_tr, X_va, y_va)
    print("[Q4] sensitivity sweeps")
    sensitivity(searches, X_tr, y_tr, X_va, y_va)
    print("[Q4] done")


if __name__ == "__main__":
    main()
