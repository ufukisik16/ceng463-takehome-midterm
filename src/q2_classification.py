"""Question 2 - Classification algorithms and error analysis.

Protocol: every candidate is tuned with the SAME 5-fold stratified CV on the training partition
(selection metric: Macro-F1). Tuned models are refitted on the full training partition and
evaluated once on the validation partition. The test partition is NOT loaded here.
"""
import json
import warnings

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, ClassifierMixin, clone
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (ConfusionMatrixDisplay, PrecisionRecallDisplay, RocCurveDisplay,
                             f1_score)
from sklearn.model_selection import GridSearchCV, StratifiedKFold, cross_val_predict
from sklearn.naive_bayes import CategoricalNB, GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline

from . import config as C
from .data import get_bank_xy
from .evaluation import CLASS_NAMES, fit_and_evaluate, results_frame, scores_of
from .preprocess import build_categorical_nb_preprocessor, build_preprocessor
from .utils import save_fig, save_table

warnings.filterwarnings("ignore", category=UserWarning)      # KBinsDiscretizer tied-bin notices
warnings.filterwarnings("ignore", category=FutureWarning)

SCORING = {"macro_f1": "f1_macro", "roc_auc": "roc_auc", "pr_auc": "average_precision",
           "accuracy": "accuracy"}
SELECT = "macro_f1"
CV = StratifiedKFold(C.CV_FOLDS, shuffle=True, random_state=C.SEED)
BEST_FILE = C.ROOT / "results" / "q2_best_params.json"


class OversampledClassifier(BaseEstimator, ClassifierMixin):
    """Random over-sampling of the minority class, applied ONLY to the data passed to fit()
    (i.e. the training partition / training folds). Prediction is unaffected."""

    def __init__(self, estimator=None, random_state=C.SEED):
        self.estimator, self.random_state = estimator, random_state

    def fit(self, X, y):
        y = np.asarray(y)
        rng = np.random.default_rng(self.random_state)
        cls, cnt = np.unique(y, return_counts=True)
        idx = [np.flatnonzero(y == c) for c in cls]
        extra = [rng.choice(i, cnt.max() - len(i), replace=True) for i in idx]
        sel = np.concatenate(idx + extra)
        self.estimator_ = clone(self.estimator).fit(X[sel], y[sel])
        self.classes_ = self.estimator_.classes_
        return self

    def predict(self, X):
        return self.estimator_.predict(X)

    def predict_proba(self, X):
        return self.estimator_.predict_proba(X)


# --------------------------------------------------------------------------- search spaces
def search_spaces():
    lin = build_preprocessor("linear")
    return {
        "Dummy (majority)": (
            Pipeline([("pre", lin), ("clf", DummyClassifier(strategy="most_frequent"))]),
            {"clf__strategy": ["most_frequent"]}),
        "Logistic Regression": (
            Pipeline([("pre", lin), ("clf", LogisticRegression(max_iter=3000, random_state=C.SEED))]),
            {"clf__C": [0.001, 0.01, 0.1, 1, 10, 100],
             "clf__class_weight": [None, "balanced"]}),
        "Naive Bayes": (
            Pipeline([("pre", lin), ("clf", GaussianNB())]),
            [  # representation is itself a tuned choice
                {"pre": [build_preprocessor("linear")], "clf": [GaussianNB()],
                 "clf__var_smoothing": [1e-9, 1e-6, 1e-3, 1e-2, 1e-1]},
                {"pre": [build_categorical_nb_preprocessor()], "clf": [CategoricalNB()],
                 "pre__ct__num__bin__n_bins": [3, 5, 10],
                 "clf__alpha": [0.01, 0.1, 1.0, 10.0]},
            ]),
        "k-NN": (
            Pipeline([("pre", lin), ("clf", KNeighborsClassifier(n_jobs=-1))]),
            {"clf__n_neighbors": [1, 5, 15, 31, 51, 101],
             "clf__weights": ["uniform", "distance"]}),
    }


def param_str(params: dict) -> str:
    out = {}
    for k, v in params.items():
        if k == "pre":
            v = "categorical-bins" if "bin" in str(v) else "one-hot+scaled"
        elif k == "clf":
            v = type(v).__name__
        out[k.replace("clf__", "").replace("pre__ct__num__bin__", "")] = v
    return ", ".join(f"{k}={v}" for k, v in out.items())


# --------------------------------------------------------------------------- (a, b) tuning
def tune(X_tr, y_tr):
    best, cv_rows, searches = {}, [], {}
    for name, (pipe, grid) in search_spaces().items():
        gs = GridSearchCV(pipe, grid, scoring=SCORING, refit=SELECT, cv=CV, n_jobs=1,
                          return_train_score=True)
        gs.fit(X_tr, y_tr)
        searches[name] = gs
        r = gs.cv_results_
        for i, p in enumerate(r["params"]):
            cv_rows.append({"model": name, "params": param_str(p),
                            **{f"cv_{m}_mean": r[f"mean_test_{m}"][i] for m in SCORING},
                            f"cv_{SELECT}_std": r[f"std_test_{SELECT}"][i],
                            f"train_{SELECT}_mean": r[f"mean_train_{SELECT}"][i],
                            "mean_fit_s": r["mean_fit_time"][i],
                            "rank": r[f"rank_test_{SELECT}"][i]})
        best[name] = {"params": param_str(gs.best_params_),
                      f"cv_{SELECT}_mean": gs.best_score_,
                      f"cv_{SELECT}_std": r[f"std_test_{SELECT}"][gs.best_index_],
                      "cv_roc_auc_mean": r["mean_test_roc_auc"][gs.best_index_]}
        print(f"  {name:22s} best CV Macro-F1={gs.best_score_:.4f}  [{best[name]['params']}]")
    cv_tab = pd.DataFrame(cv_rows).sort_values(["model", "rank"])
    save_table(cv_tab, "q2_cv_grid_results")
    best_tab = pd.DataFrame([{"model": k, **v} for k, v in best.items()])
    save_table(best_tab, "q2_best_configurations")
    return searches, cv_tab


def plot_tuning(cv_tab):
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.6))
    lr = cv_tab[cv_tab.model == "Logistic Regression"].copy()
    lr["C"] = lr.params.str.extract(r"C=([\d.e-]+)")[0].astype(float)
    lr["cw"] = lr.params.str.extract(r"class_weight=(\w+)")[0]
    for cw, g in lr.groupby("cw"):
        g = g.sort_values("C")
        axes[0].errorbar(g.C, g.cv_macro_f1_mean, g.cv_macro_f1_std, marker="o", capsize=3, label=f"class_weight={cw}")
    axes[0].set_xscale("log"); axes[0].set_xlabel("C (inverse regularisation)"); axes[0].set_title("Logistic Regression")
    kn = cv_tab[cv_tab.model == "k-NN"].copy()
    kn["k"] = kn.params.str.extract(r"n_neighbors=(\d+)")[0].astype(int)
    kn["w"] = kn.params.str.extract(r"weights=(\w+)")[0]
    for w, g in kn.groupby("w"):
        g = g.sort_values("k")
        axes[1].errorbar(g.k, g.cv_macro_f1_mean, g.cv_macro_f1_std, marker="o", capsize=3, label=f"weights={w}")
        axes[1].plot(g.k, g.train_macro_f1_mean, ls=":", c=axes[1].lines[-1].get_color(), label=f"train, {w}")
    axes[1].set_xscale("log"); axes[1].set_xlabel("k (neighbours)"); axes[1].set_title("k-NN")
    nb = cv_tab[cv_tab.model == "Naive Bayes"].copy()
    g = nb[nb.params.str.contains("GaussianNB")].copy()
    g["vs"] = g.params.str.extract(r"var_smoothing=([\d.e-]+)")[0].astype(float)
    g = g.sort_values("vs")
    axes[2].errorbar(g.vs, g.cv_macro_f1_mean, g.cv_macro_f1_std, marker="o", capsize=3, label="Gaussian (one-hot, var_smoothing)")
    c = nb[nb.params.str.contains("CategoricalNB")].copy()
    c["a"] = c.params.str.extract(r"alpha=([\d.e-]+)")[0].astype(float)
    c["b"] = c.params.str.extract(r"n_bins=(\d+)")[0].astype(int)
    for b, gg in c.groupby("b"):
        gg = gg.sort_values("a")
        axes[2].errorbar(gg.a, gg.cv_macro_f1_mean, gg.cv_macro_f1_std, marker="s", capsize=3, label=f"Categorical, {b} bins (alpha)")
    axes[2].set_xscale("log"); axes[2].set_xlabel("smoothing parameter"); axes[2].set_title("Naive Bayes")
    for ax in axes:
        ax.set_ylabel(f"{C.CV_FOLDS}-fold CV Macro-F1"); ax.legend(fontsize=7)
    fig.suptitle("Hyper-parameter tuning on the training partition (error bars = std over folds)", y=1.02)
    save_fig(fig, "q2_tuning_curves")


# --------------------------------------------------------------------------- (c) validation
def validate(searches, X_tr, y_tr, X_va, y_va):
    rows, preds, scores = [], {}, {}
    for name, gs in searches.items():
        m, p, s = fit_and_evaluate(name, clone(gs.best_estimator_), X_tr, y_tr, X_va, y_va)
        rows.append(m); preds[name], scores[name] = p, s
    tab = results_frame(rows)
    save_table(tab[["model", "accuracy", "macro_f1", "roc_auc", "pr_auc", "fit_s", "predict_s"]],
               "q2_validation_metrics")
    per_class = []
    for r in rows:
        for c, lab in enumerate(CLASS_NAMES):
            per_class.append({"model": r["model"], "class": lab, "precision": r[f"precision_{c}"],
                              "recall": r[f"recall_{c}"], "f1": r[f"f1_{c}"]})
    save_table(pd.DataFrame(per_class), "q2_validation_per_class")
    save_table(tab[["model", "TN", "FP", "FN", "TP"]], "q2_validation_confusion")

    fig, axes = plt.subplots(1, len(rows), figsize=(3.2 * len(rows), 3))
    for ax, (name, p) in zip(axes, preds.items()):
        ConfusionMatrixDisplay.from_predictions(y_va, p, display_labels=["no", "yes"], ax=ax,
                                                colorbar=False, cmap="Blues", values_format="d")
        ax.set_title(name, fontsize=9)
    save_fig(fig, "q2_confusion_matrices")

    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for name, s in scores.items():
        RocCurveDisplay.from_predictions(y_va, s, name=name, ax=axes[0])
        PrecisionRecallDisplay.from_predictions(y_va, s, name=name, ax=axes[1])
    axes[0].plot([0, 1], [0, 1], "k--", lw=0.7)
    axes[1].axhline(y_va.mean(), c="k", ls="--", lw=0.7, label="prevalence")
    for ax in axes:
        ax.legend(fontsize=7)
    axes[0].set_title("ROC (validation)"); axes[1].set_title("Precision-Recall (validation)")
    save_fig(fig, "q2_roc_pr_curves")
    return tab, preds, scores


# --------------------------------------------------------------------------- (d) imbalance
def imbalance_study(searches, X_tr, y_tr, X_va, y_va):
    """Controlled interventions on the two tunable discriminative models. All other
    hyper-parameters are held at their tuned values; only the imbalance handling changes."""
    rows = []
    lr_best = clone(searches["Logistic Regression"].best_estimator_)
    knn_best = clone(searches["k-NN"].best_estimator_)
    variants = {}
    lr0 = clone(lr_best).set_params(clf__class_weight=None)
    variants["Logistic Regression"] = {
        "none": lr0,
        "class_weight=balanced": clone(lr_best).set_params(clf__class_weight="balanced"),
        "random oversampling (train only)": Pipeline([("pre", build_preprocessor("linear")),
                                                      ("clf", OversampledClassifier(clone(lr0.named_steps["clf"])))]),
        "threshold moved (OOF-tuned)": lr0,
    }
    variants["k-NN"] = {
        "none": knn_best,
        "random oversampling (train only)": Pipeline([("pre", build_preprocessor("linear")),
                                                      ("clf", OversampledClassifier(clone(knn_best.named_steps["clf"])))]),
        "threshold moved (OOF-tuned)": knn_best,
    }
    thr_rows = []
    for model, vs in variants.items():
        for vname, est in vs.items():
            thr = None
            if vname.startswith("threshold"):
                # threshold chosen on out-of-fold TRAINING predictions only
                oof = cross_val_predict(clone(est), X_tr, y_tr, cv=CV, method="predict_proba")[:, 1]
                grid = np.linspace(0.02, 0.98, 97)
                f1s = [f1_score(y_tr, (oof >= t).astype(int), average="macro") for t in grid]
                thr = float(grid[int(np.argmax(f1s))])
                thr_rows += [{"model": model, "threshold": t, "oof_train_macro_f1": f}
                             for t, f in zip(grid, f1s)]
            m, _, _ = fit_and_evaluate(model, clone(est), X_tr, y_tr, X_va, y_va, threshold=thr)
            m.update(intervention=vname, threshold=0.5 if thr is None else thr)
            rows.append(m)
    tab = pd.DataFrame(rows)[["model", "intervention", "threshold", "accuracy", "macro_f1",
                              "recall_0", "recall_1", "precision_1", "FN", "FP", "roc_auc", "pr_auc"]]
    save_table(tab, "q2_imbalance_interventions")
    tdf = pd.DataFrame(thr_rows)
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.6))
    for model, g in tdf.groupby("model"):
        axes[0].plot(g.threshold, g.oof_train_macro_f1, label=model)
    axes[0].axvline(0.5, c="grey", ls=":", lw=0.8)
    axes[0].set_xlabel("decision threshold"); axes[0].set_ylabel("OOF Macro-F1 (training partition)")
    axes[0].set_title("Threshold selection on training folds"); axes[0].legend(fontsize=8)
    lab = tab.model.str.replace("Logistic Regression", "LR") + " | " + tab.intervention
    y = np.arange(len(tab))[::-1]
    axes[1].barh(y - 0.2, tab.recall_1, 0.4, label="recall, class yes")
    axes[1].barh(y + 0.2, tab.recall_0, 0.4, label="recall, class no")
    for yy, a, f in zip(y, tab.accuracy, tab.macro_f1):
        axes[1].text(1.01, yy, f"acc={a:.3f}  mF1={f:.3f}", va="center", fontsize=7)
    axes[1].set_yticks(y, lab, fontsize=7); axes[1].set_xlim(0, 1.45)
    axes[1].set_title("Validation: class-wise recall per intervention")
    axes[1].legend(fontsize=7, loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=2)
    save_fig(fig, "q2_imbalance_interventions")
    return tab


# --------------------------------------------------------------------------- (e) errors
def error_analysis(name, model, X_tr, y_tr, X_va, y_va, n_each=10):
    model = clone(model).fit(X_tr, y_tr)
    s = scores_of(model, X_va)
    p = model.predict(X_va)
    df = X_va.copy()
    df["y_true"], df["y_pred"], df["p_yes"] = y_va.values, p, s
    df["error"] = np.where((df.y_true == 1) & (df.y_pred == 0), "FN",
                           np.where((df.y_true == 0) & (df.y_pred == 1), "FP", "correct"))
    fn = df[df.error == "FN"].nsmallest(n_each, "p_yes")     # most confidently missed subscribers
    fp = df[df.error == "FP"].nlargest(n_each, "p_yes")      # most confident false alarms
    border = df[df.error != "correct"].assign(d=lambda d: (d.p_yes - 0.5).abs()).nsmallest(5, "d").drop(columns="d")
    ex = pd.concat([fn.assign(group="confident FN"), fp.assign(group="confident FP"),
                    border.assign(group="borderline error")])
    ex.insert(0, "val_row", ex.index)
    save_table(ex, "q2_error_examples", float_format="%.3f")

    # error rates by input segment (validation only)
    seg = df.assign(previously_contacted=np.where(X_va.pdays != C.PDAYS_SENTINEL, "yes", "no"),
                    age_group=pd.cut(X_va.age, [0, 25, 35, 50, 60, 120]).astype(str),
                    euribor3m_bin=pd.cut(X_va.euribor3m, [0, 1, 2, 4, 6]).astype(str))
    rows = []
    for col in ["poutcome", "previously_contacted", "contact", "month", "age_group", "euribor3m_bin",
                "job", "default"]:
        for lvl, g in seg.groupby(col):
            pos, neg = g[g.y_true == 1], g[g.y_true == 0]
            rows.append({"feature": col, "level": lvl, "n": len(g), "pos_rate": g.y_true.mean(),
                         "error_rate": (g.error != "correct").mean(),
                         "FN_rate_among_pos": (pos.error == "FN").mean() if len(pos) else np.nan,
                         "FP_rate_among_neg": (neg.error == "FP").mean() if len(neg) else np.nan,
                         "mean_p_yes": g.p_yes.mean()})
    seg_tab = pd.DataFrame(rows)
    save_table(seg_tab, "q2_error_by_segment", float_format="%.3f")

    fig, ax = plt.subplots(figsize=(6, 3.4))
    bins = np.linspace(0, 1, 41)
    ax.hist(df[df.y_true == 0].p_yes, bins, alpha=0.6, label="true no", density=True)
    ax.hist(df[df.y_true == 1].p_yes, bins, alpha=0.6, label="true yes", density=True)
    ax.axvline(0.5, c="k", ls="--", lw=0.8)
    ax.set_xlabel("predicted P(yes)"); ax.set_ylabel("density")
    ax.set_title(f"Validation score distribution - {name}"); ax.legend()
    save_fig(fig, "q2_score_distribution")
    print(f"  error analysis on '{name}': FN={int((df.error == 'FN').sum())}, FP={int((df.error == 'FP').sum())}")
    return ex, seg_tab


def main():
    X_tr, y_tr, X_va, y_va, _, _ = get_bank_xy()      # test partition discarded here
    print(f"[Q2] train={len(y_tr)} val={len(y_va)}")
    print("[Q2a,b] tuning (5-fold CV on train, select by Macro-F1)")
    searches, cv_tab = tune(X_tr, y_tr)
    plot_tuning(cv_tab)
    print("[Q2c] validation evaluation")
    val_tab, preds, scores = validate(searches, X_tr, y_tr, X_va, y_va)
    print(val_tab[["model", "accuracy", "macro_f1", "recall_1", "roc_auc", "pr_auc"]].to_string(index=False))
    print("[Q2d] imbalance interventions")
    imb = imbalance_study(searches, X_tr, y_tr, X_va, y_va)
    print(imb.to_string(index=False))
    # finalized candidate for error analysis = best CV Macro-F1 among non-dummy models (CV, not validation)
    cands = {k: v for k, v in searches.items() if not k.startswith("Dummy")}
    final = max(cands, key=lambda k: cands[k].best_score_)
    print(f"[Q2e] error analysis on finalized candidate: {final}")
    error_analysis(final, cands[final].best_estimator_, X_tr, y_tr, X_va, y_va)
    BEST_FILE.write_text(json.dumps({k: {"params": param_str(v.best_params_),
                                         "cv_macro_f1": v.best_score_} for k, v in searches.items()},
                                    indent=2))


if __name__ == "__main__":
    main()
