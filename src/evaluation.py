"""Shared evaluation helpers for the classification task."""
import time

import numpy as np
import pandas as pd
from sklearn.metrics import (accuracy_score, average_precision_score, confusion_matrix,
                             f1_score, precision_recall_fscore_support, roc_auc_score)

CLASS_NAMES = ["no (0)", "yes (1)"]


def scores_of(model, X):
    """Probability (or decision score) for the positive class, or None if unavailable."""
    if hasattr(model, "predict_proba"):
        return model.predict_proba(X)[:, 1]
    if hasattr(model, "decision_function"):
        return model.decision_function(X)
    return None


def classification_metrics(y_true, y_pred, y_score=None) -> dict:
    p, r, f, s = precision_recall_fscore_support(y_true, y_pred, labels=[0, 1], zero_division=0)
    out = {"accuracy": accuracy_score(y_true, y_pred),
           "macro_f1": f1_score(y_true, y_pred, average="macro", zero_division=0),
           "precision_0": p[0], "recall_0": r[0], "f1_0": f[0],
           "precision_1": p[1], "recall_1": r[1], "f1_1": f[1]}
    if y_score is not None and len(np.unique(y_score)) > 1:
        out["roc_auc"] = roc_auc_score(y_true, y_score)
        out["pr_auc"] = average_precision_score(y_true, y_score)
    else:   # constant scores (e.g. dummy): AUC = 0.5, AP = prevalence
        out["roc_auc"] = 0.5
        out["pr_auc"] = float(np.mean(y_true))
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    out.update(TN=tn, FP=fp, FN=fn, TP=tp)
    return out


def fit_and_evaluate(name, model, X_tr, y_tr, X_ev, y_ev, threshold=None):
    t0 = time.perf_counter(); model.fit(X_tr, y_tr); t_fit = time.perf_counter() - t0
    t0 = time.perf_counter()
    score = scores_of(model, X_ev)
    pred = model.predict(X_ev) if threshold is None else (score >= threshold).astype(int)
    t_pred = time.perf_counter() - t0
    m = classification_metrics(y_ev, pred, score)
    m.update(model=name, fit_s=t_fit, predict_s=t_pred)
    return m, pred, score


def results_frame(rows):
    df = pd.DataFrame(rows)
    first = ["model"]
    return df[first + [c for c in df.columns if c not in first]]
