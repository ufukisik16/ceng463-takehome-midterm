"""Question 1 - Data preparation, leakage control and experimental design.

Outputs (results/tables, results/figures):
  q1_dataset_summary, q1_audit_table, q1_class_distribution, q1_split_sizes,
  q1_strat_vs_random, q1_preprocessing_by_family, q1_leakage_demo   (tables)
  q1_class_distribution, q1_numeric_correlation, q1_strat_vs_random,
  q1_leakage_demo, q1_protocol_diagram                               (figures)

Only the TRAINING partition is used for any cross-validation here; validation and test
partitions are created and saved but not used for any model fitting or scoring.
"""
import time

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import FancyBboxPatch
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from . import config as C
from .data import get_bank_xy, load_bank, load_bank_raw, make_bank_splits, save_splits
from .preprocess import build_preprocessor
from .utils import save_fig, save_table

SCORING = {"roc_auc": "roc_auc", "pr_auc": "average_precision", "macro_f1": "f1_macro"}


# ----------------------------------------------------------------------------- (a) audit
def audit(raw: pd.DataFrame):
    df = raw.copy()
    rows = []
    num_cols = C.BANK_NUMERIC + C.BANK_LEAKY
    corr = df[num_cols].corr().abs()
    for col in df.columns:
        s = df[col]
        is_num = pd.api.types.is_numeric_dtype(s)
        role = ("target" if col == C.BANK_TARGET else
                "excluded (post-outcome)" if col in C.BANK_LEAKY else "feature")
        r = {"column": col, "role": role, "type": "numeric" if is_num else "categorical",
             "n_unique": s.nunique(), "n_NaN": int(s.isna().sum()),
             "n_unknown": int((s == "unknown").sum()) if not is_num else 0}
        r["pct_unknown"] = 100 * r["n_unknown"] / len(s)
        notes = []
        if is_num:
            q1, q3 = s.quantile([.25, .75])
            iqr = q3 - q1
            n_ext = int(((s < q1 - 3 * iqr) | (s > q3 + 3 * iqr)).sum()) if iqr > 0 else 0
            r.update(min=s.min(), median=s.median(), max=s.max(), skew=s.skew(), n_extreme_3IQR=n_ext)
            if col == "pdays":
                notes.append(f"sentinel 999 in {100 * (s == 999).mean():.1f}% of rows")
            if col == "duration":
                notes.append("known only after call ends; duration=0 rows: "
                             f"{int((s == 0).sum())}")
            hi = corr[col].drop(col)
            hi = hi[hi >= 0.9]
            if len(hi):
                notes.append("|r|>=0.9 with " + ", ".join(hi.index))
        else:
            r.update(min=np.nan, median=np.nan, max=np.nan, skew=np.nan, n_extreme_3IQR=np.nan)
            vc = s.value_counts()
            rare = vc[vc < 30]
            if len(rare):
                notes.append("rare levels (<30): " + ", ".join(f"{k}={v}" for k, v in rare.items()))
        r["notes"] = "; ".join(notes)
        rows.append(r)
    tab = pd.DataFrame(rows)
    save_table(tab, "q1_audit_table", float_format="%.2f")

    summary = pd.DataFrame([
        ("rows (raw)", len(raw)), ("columns (raw)", raw.shape[1]),
        ("exact duplicate rows", int(raw.duplicated().sum())),
        ("rows after de-duplication", len(raw.drop_duplicates())),
        ("numeric features used", len(C.BANK_NUMERIC)),
        ("categorical features used", len(C.BANK_CATEGORICAL)),
        ("excluded features", ", ".join(C.BANK_LEAKY)),
        ("cells equal to 'unknown'", int((raw == "unknown").sum().sum())),
        ("rows with >=1 'unknown'", int((raw == "unknown").any(axis=1).sum())),
        ("NaN cells", int(raw.isna().sum().sum())),
    ], columns=["quantity", "value"])
    save_table(summary, "q1_dataset_summary")

    cd = raw[C.BANK_TARGET].value_counts().rename_axis("class").reset_index(name="count")
    cd["proportion"] = cd["count"] / cd["count"].sum()
    save_table(cd, "q1_class_distribution")

    fig, ax = plt.subplots(figsize=(4, 3))
    ax.bar(cd["class"], cd["count"], color=["#4C72B0", "#DD8452"])
    for i, (c, p) in enumerate(zip(cd["count"], cd["proportion"])):
        ax.text(i, c, f"{c}\n({p:.1%})", ha="center", va="bottom", fontsize=9)
    ax.set_ylabel("count"); ax.set_title("Target y (term deposit subscribed)")
    ax.set_ylim(0, cd["count"].max() * 1.2)
    save_fig(fig, "q1_class_distribution")

    fig, ax = plt.subplots(figsize=(6.5, 5.5))
    cm = raw[num_cols].corr()
    im = ax.imshow(cm, cmap="RdBu_r", vmin=-1, vmax=1)
    ax.set_xticks(range(len(num_cols)), num_cols, rotation=60, ha="right")
    ax.set_yticks(range(len(num_cols)), num_cols)
    for i in range(len(num_cols)):
        for j in range(len(num_cols)):
            ax.text(j, i, f"{cm.iloc[i, j]:.2f}", ha="center", va="center", fontsize=7)
    fig.colorbar(im, ax=ax, shrink=0.8, label="Pearson r")
    ax.set_title("Numeric predictor correlations (raw data)")
    save_fig(fig, "q1_numeric_correlation")
    return tab


# ----------------------------------------------------------------------------- (b) splits
def splits_and_sampling(df: pd.DataFrame):
    y = df[C.BANK_TARGET].values
    p = y.mean()
    sp = make_bank_splits(df, C.SEED, stratify=True)
    save_splits(sp, "bank")
    sizes = pd.DataFrame([{"partition": k, "n": len(v), "n_pos": int(y[v].sum()),
                           "pos_rate": y[v].mean(), "fraction": len(v) / len(y)}
                          for k, v in sp.items()])
    save_table(sizes, "q1_split_sizes")

    # Repeat both sampling schemes over many seeds, on the full data and on small subsamples
    rng = np.random.default_rng(C.SEED)
    rows = []
    n_rep = 300
    for n_sub in (len(df), 2000, 300):
        for rep in range(n_rep):
            if n_sub < len(df):
                sub = rng.choice(len(df), n_sub, replace=False)
            else:
                sub = np.arange(len(df))
            d_sub = df.iloc[sub].reset_index(drop=True)
            p_sub = d_sub[C.BANK_TARGET].mean()
            for strat in (True, False):
                s = make_bank_splits(d_sub, seed=1000 + rep, stratify=strat)
                ys = d_sub[C.BANK_TARGET].values
                for part, idx in s.items():
                    rows.append({"n_total": n_sub, "scheme": "stratified" if strat else "random",
                                 "rep": rep, "partition": part, "n_part": len(idx),
                                 "pos_rate": ys[idx].mean(),
                                 "abs_dev_pp": 100 * abs(ys[idx].mean() - p_sub),
                                 "n_pos": int(ys[idx].sum())})
    res = pd.DataFrame(rows)
    agg = (res.groupby(["n_total", "scheme", "partition"])
              .agg(mean_abs_dev_pp=("abs_dev_pp", "mean"),
                   p95_abs_dev_pp=("abs_dev_pp", lambda v: np.percentile(v, 95)),
                   max_abs_dev_pp=("abs_dev_pp", "max"),
                   min_n_pos=("n_pos", "min"))
              .reset_index().sort_values(["n_total", "partition", "scheme"], ascending=[False, True, True]))
    save_table(agg, "q1_strat_vs_random", float_format="%.3f")

    fig, axes = plt.subplots(1, 3, figsize=(11, 3.4), sharey=False)
    for ax, n_sub in zip(axes, (len(df), 2000, 300)):
        r = res[(res.n_total == n_sub) & (res.partition == "test")]
        data = [r[r.scheme == "stratified"].abs_dev_pp, r[r.scheme == "random"].abs_dev_pp]
        ax.boxplot(data, tick_labels=["stratified", "random"], showfliers=True)
        ax.set_title(f"n = {n_sub}", fontsize=10)
        ax.set_ylabel("|test pos. rate - overall| (pp)")
    fig.suptitle(f"Test-partition class-proportion deviation over {n_rep} seeds: stratified vs ordinary random", y=1.03)
    save_fig(fig, "q1_strat_vs_random")
    return sizes, agg, p


# ----------------------------------------------------------------------------- (c) pipeline
def preprocessing_table():
    X_tr, y_tr, *_ = get_bank_xy()
    pre = build_preprocessor("linear").fit(X_tr)
    n_out = pre.transform(X_tr.head(5)).shape[1]
    # demonstrate unknown-category handling on a synthetic row (not real data)
    probe = X_tr.head(1).copy()
    probe["job"] = "astronaut"           # a level never seen in training
    probe_out = pre.transform(probe)
    job_cols = [i for i, n in enumerate(pre.get_feature_names_out()) if n.startswith("job_")]
    tab = pd.DataFrame([
        ("Logistic Regression", "median impute + missing indicator, standardise", "one-hot (ignore unseen)", "yes"),
        ("k-NN", "median impute + missing indicator, standardise", "one-hot (ignore unseen)", "yes (distance-based)"),
        ("Gaussian NB", "median impute + missing indicator, standardise (optional)", "one-hot", "no (per-feature variance)"),
        ("Categorical NB", "median impute, quantile binning", "ordinal codes", "no"),
        ("Decision tree / RF / boosting", "median impute + missing indicator, no scaling", "one-hot or ordinal", "no (split thresholds invariant)"),
    ], columns=["model family", "numeric", "categorical", "scaling needed"])
    save_table(tab, "q1_preprocessing_by_family")
    print(f"[Q1c] linear preprocessor output dims: {n_out}; "
          f"unseen job level -> one-hot sum = {probe_out[0, job_cols].sum():.0f}")
    return n_out


# ----------------------------------------------------------------------------- (d) leakage
def leakage_demo():
    cv = StratifiedKFold(C.CV_FOLDS, shuffle=True, random_state=C.SEED)
    rows = []

    def run(name, valid, est, X, y):
        t = time.perf_counter()
        r = cross_validate(est, X, y, cv=cv, scoring=SCORING, n_jobs=1)
        row = {"experiment": name, "procedure": "VALID" if valid else "INVALID (demonstration only)"}
        for k in SCORING:
            row[f"{k}_mean"] = r[f"test_{k}"].mean()
            row[f"{k}_std"] = r[f"test_{k}"].std()
        row["seconds"] = time.perf_counter() - t
        rows.append(row)
        print(f"  {name:55s} AUC={row['roc_auc_mean']:.4f}  PR-AUC={row['pr_auc_mean']:.4f}")

    lr = lambda: LogisticRegression(max_iter=2000, random_state=C.SEED)  # noqa: E731

    # A) post-outcome / target-derived feature (`duration`)
    X_tr, y_tr, *_ = get_bank_xy(include_leaky=False)
    X_trL, y_trL, *_ = get_bank_xy(include_leaky=True)
    run("A: real features, duration excluded", True,
        Pipeline([("pre", build_preprocessor("linear")), ("clf", lr())]), X_tr, y_tr)
    run("A: real features + duration (post-outcome leak)", False,
        Pipeline([("pre", build_preprocessor("linear", numeric=C.BANK_NUMERIC + C.BANK_LEAKY)),
                  ("clf", lr())]), X_trL, y_trL)

    # B) global preprocessing: scaler fitted on ALL training rows before CV
    pre_all = build_preprocessor("linear").fit(X_tr)          # INVALID: sees every CV fold
    Z = pre_all.transform(X_tr)
    run("B: preprocessing fitted inside each CV fold", True,
        Pipeline([("pre", build_preprocessor("linear")), ("clf", lr())]), X_tr, y_tr)
    run("B: preprocessing fitted on all rows before CV", False, lr(), Z, y_tr)

    # C) feature selection on all rows, pure-noise features (true signal = none -> AUC 0.5)
    rng = np.random.default_rng(C.SEED)
    n_noise, k = 1000, 20
    N = rng.standard_normal((len(y_tr), n_noise)).astype(np.float32)
    run(f"C: {n_noise} noise feats, SelectKBest(k={k}) inside CV", True,
        Pipeline([("sel", SelectKBest(f_classif, k=k)), ("sc", StandardScaler()), ("clf", lr())]), N, y_tr)
    sel = SelectKBest(f_classif, k=k).fit(N, y_tr)            # INVALID: uses labels of all folds
    run(f"C: {n_noise} noise feats, SelectKBest(k={k}) on all rows", False,
        Pipeline([("sc", StandardScaler()), ("clf", lr())]), sel.transform(N), y_tr)

    tab = pd.DataFrame(rows)
    save_table(tab, "q1_leakage_demo")

    fig, ax = plt.subplots(figsize=(8, 3.6))
    labels = [r["experiment"] for r in rows]
    colors = ["#4C72B0" if r["procedure"] == "VALID" else "#C44E52" for r in rows]
    ypos = np.arange(len(rows))[::-1]
    ax.barh(ypos, tab["roc_auc_mean"], xerr=tab["roc_auc_std"], color=colors)
    for yp, v in zip(ypos, tab["roc_auc_mean"]):
        ax.text(v + 0.01, yp, f"{v:.3f}", va="center", fontsize=8)
    ax.set_yticks(ypos, labels, fontsize=8)
    ax.axvline(0.5, ls="--", c="grey", lw=0.8)
    ax.set_xlim(0.4, 1.05); ax.set_xlabel(f"{C.CV_FOLDS}-fold CV ROC-AUC on training partition")
    ax.set_title("Leakage demonstration (blue = valid, red = INVALID procedure)")
    save_fig(fig, "q1_leakage_demo")
    return tab


# ----------------------------------------------------------------------------- (e) diagram
def protocol_diagram(sizes):
    n = dict(zip(sizes.partition, sizes.n))
    fig, ax = plt.subplots(figsize=(11, 5.2))
    ax.set_xlim(0, 11); ax.set_ylim(0, 6); ax.axis("off")

    def box(x, y, w, h, text, fc):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.05", fc=fc, ec="k", lw=0.8))
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=8.5)

    def arrow(x1, y1, x2, y2):
        ax.annotate("", (x2, y2), (x1, y1), arrowprops=dict(arrowstyle="->", lw=1))

    box(0.2, 4.6, 2.2, 1.0, "Raw data\nbank-additional-full\n41,188 rows", "#eeeeee")
    box(2.9, 4.6, 2.3, 1.0, "Drop 12 exact duplicates\nexclude `duration`\ny -> {0,1}", "#eeeeee")
    box(5.7, 4.6, 2.6, 1.0, f"Stratified split, seed={C.SEED}\n60 / 20 / 20", "#eeeeee")
    arrow(2.4, 5.1, 2.9, 5.1); arrow(5.2, 5.1, 5.7, 5.1)
    box(0.4, 2.4, 3.0, 1.4, f"TRAIN  (n={n['train']})\nfit imputer / scaler / encoder\n"
                            f"{C.CV_FOLDS}-fold stratified CV\nhyper-parameter tuning", "#cfe2f3")
    box(4.0, 2.4, 3.0, 1.4, f"VALIDATION  (n={n['val']})\nmodel comparison, error analysis,\n"
                            "robustness, bootstrap CI", "#d9ead3")
    box(7.6, 2.4, 3.1, 1.4, f"TEST  (n={n['test']})\nuntouched until hyper-parameters\n"
                            "and selection rule are frozen", "#f4cccc")
    for x in (1.9, 5.5, 9.15):
        arrow(7.0, 4.6, x, 3.8)
    box(0.4, 0.3, 6.6, 1.3, "Model selection (Q5): CV mean/std + validation metrics, robustness,\n"
                            "cost, interpretability -> weighted table + sensitivity analysis\n"
                            "-> FREEZE configs & selection rule", "#fff2cc")
    box(7.6, 0.3, 3.1, 1.3, "ONE final evaluation of all\nfrozen candidates on test\n-> report, no re-tuning", "#f4cccc")
    arrow(1.9, 2.4, 2.5, 1.6); arrow(5.5, 2.4, 4.9, 1.6); arrow(7.0, 0.95, 7.6, 0.95)
    arrow(9.15, 2.4, 9.15, 1.6)
    ax.text(9.15, 2.0, "  used once", fontsize=7.5, color="#990000")
    ax.set_title("Experimental protocol (classification task, Questions 1, 2, 4, 5)", fontsize=11)
    save_fig(fig, "q1_protocol_diagram")


def main():
    raw = load_bank_raw()
    print("[Q1a] audit"); audit(raw)
    df = load_bank()
    print("[Q1b] splits"); sizes, agg, p = splits_and_sampling(df)
    print(sizes.to_string(index=False))
    print(agg.to_string(index=False))
    print("[Q1c] preprocessing"); preprocessing_table()
    print("[Q1d] leakage demonstration"); leakage_demo()
    print("[Q1e] protocol diagram"); protocol_diagram(sizes)


if __name__ == "__main__":
    main()
