"""Compact, report-ready LaTeX tables (bare booktabs tabulars) built from the saved CSVs in results/tables.

The full tables (every column / row) stay in results/tables/*.csv|.tex and are listed in the report appendix;
this script only selects columns/rows, renames headers and rounds numbers. It recomputes nothing and never
touches data or models.   Run:  python -m src.report_tables   -> results/report_tables/*.tex
"""
import re

import numpy as np
import pandas as pd

from . import config as C

SRC = C.TABLES
OUT = C.ROOT / "results" / "report_tables"
OUT.mkdir(parents=True, exist_ok=True)


def rd(name):
    return pd.read_csv(SRC / f"{name}.csv")


def fmt_num(x, d=3):
    if isinstance(x, (bool, np.bool_)):
        return "yes" if x else ""
    if isinstance(x, (int, np.integer)):
        return f"{x:,}"
    if isinstance(x, (float, np.floating)):
        if np.isnan(x):
            return "--"
        if float(x).is_integer() and abs(x) >= 1000:
            return f"{int(x):,}"
        if abs(x) >= 1000:
            return f"{x:,.0f}"
        return f"{x:.{d}f}"
    return str(x)


def tex_escape(s):
    s = str(s)
    for a, b in (("\\", r"\textbackslash{}"), ("&", r"\&"), ("%", r"\%"), ("$", r"\$"), ("#", r"\#"),
                 ("_", r"\_"), ("{", r"\{"), ("}", r"\}"), ("~", r"\textasciitilde{}"), ("^", r"\^{}")):
        s = s.replace(a, b)
    return s.replace("<=", r"$\le$").replace(">=", r"$\ge$").replace(" > ", r" $>$ ").replace(" < ", r" $<$ ")


def write(df, name, d=3, align=None, wrap=None):
    """wrap: {column: width} -> p{width} column (long text)."""
    df = df.copy()
    wrap = wrap or {}
    cols = list(df.columns)
    if align is None:
        align = "".join(f">{{\\raggedright\\arraybackslash}}p{{{wrap[c]}}}" if c in wrap else
                        ("r" if pd.api.types.is_numeric_dtype(df[c]) and not pd.api.types.is_bool_dtype(df[c]) else "l")
                        for c in cols)
    lines = [r"\begin{tabular}{" + align + "}", r"\toprule",
             " & ".join(tex_escape(c) for c in cols) + r" \\", r"\midrule"]
    for _, r in df.iterrows():
        lines.append(" & ".join(tex_escape(fmt_num(r[c], d)) for c in cols) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    (OUT / f"{name}.tex").write_text("\n".join(lines) + "\n")


def pm(m, s, d=3):
    return [f"{a:.{d}f} ± {b:.{d}f}" for a, b in zip(m, s)]


def pm_int(m, s):
    return [f"{a:,.0f} ± {b:,.0f}" for a, b in zip(m, s)]


# ------------------------------------------------------------------------------------------- search spaces
def search_space(name, models=None):
    g = rd(name)
    rows = []
    for m, sub in g.groupby("model", sort=False):
        if models and m not in models:
            continue
        vals = {}
        for p in sub.params:
            for kv in re.split(r",\s*(?=[A-Za-z_][\w.]*=)", p):
                if "=" in kv:
                    k, v = kv.split("=", 1)
                    vals.setdefault(k.strip(), [])
                    if v not in vals[k.strip()]:
                        vals[k.strip()].append(v)
        def order(v):
            try:
                return sorted(v, key=lambda x: (x == "None", float(x) if x != "None" else 0))
            except ValueError:
                return v
        rows.append({"model": m, "configs": len(sub),
                     "grid": "; ".join(f"{k} ∈ {{{', '.join(order(v))}}}" for k, v in vals.items())})
    return pd.DataFrame(rows)


def main():
    # ============================== Q1
    write(rd("q1_dataset_summary"), "q1_dataset_summary")
    write(rd("q1_class_distribution"), "q1_class_distribution")
    write(rd("q1_split_sizes"), "q1_split_sizes")
    a = rd("q1_audit_table")
    write(a[["column", "role", "type", "n_unique", "n_unknown", "pct_unknown", "min", "median", "max",
             "n_extreme_3IQR", "notes"]], "q1_audit_table", d=2, wrap={"notes": "5.2cm"})
    s = rd("q1_strat_vs_random")
    s = s.pivot_table(index=["n_total", "partition"], columns="scheme",
                      values=["mean_abs_dev_pp", "max_abs_dev_pp"]).reset_index()
    s.columns = ["n total", "partition", "max |dev| random (pp)", "max |dev| stratified (pp)",
                 "mean |dev| random (pp)", "mean |dev| stratified (pp)"]
    s = s.sort_values(["n total", "partition"], ascending=[False, True])
    write(s[["n total", "partition", "mean |dev| random (pp)", "mean |dev| stratified (pp)",
             "max |dev| random (pp)", "max |dev| stratified (pp)"]], "q1_strat_vs_random")
    l = rd("q1_leakage_demo")
    write(pd.DataFrame({"experiment": l.experiment, "procedure": l.procedure,
                        "ROC-AUC (CV)": pm(l.roc_auc_mean, l.roc_auc_std),
                        "Macro-F1 (CV)": pm(l.macro_f1_mean, l.macro_f1_std)}),
          "q1_leakage_demo", wrap={"experiment": "6.5cm"})
    write(rd("q1_preprocessing_by_family"), "q1_preprocessing_by_family", wrap={"model family": "3cm", "numeric": "4cm", "categorical": "4cm"})

    # ============================== Q2
    b = rd("q2_best_configurations")
    write(pd.DataFrame({"model": b.model, "selected configuration": b.params,
                        "CV Macro-F1": pm(b.cv_macro_f1_mean, b.cv_macro_f1_std),
                        "CV ROC-AUC": b.cv_roc_auc_mean}), "q2_best_configurations", wrap={"selected configuration": "6cm"})
    write(rd("q2_validation_metrics"), "q2_validation_metrics")
    write(rd("q2_validation_per_class"), "q2_validation_per_class")
    write(rd("q2_validation_confusion"), "q2_validation_confusion")
    i = rd("q2_imbalance_interventions")
    write(i[["model", "intervention", "threshold", "accuracy", "macro_f1", "recall_1", "precision_1", "FN", "FP", "pr_auc"]],
          "q2_imbalance_interventions", wrap={"intervention": "3.6cm"})
    e = rd("q2_error_examples")
    write(e[["val_row", "group", "y_true", "y_pred", "p_yes", "age", "job", "contact", "month", "poutcome",
             "previous", "euribor3m", "nr.employed"]], "q2_error_examples")
    g = rd("q2_error_by_segment")
    write(g[g.feature.isin(["poutcome", "previously_contacted", "contact", "euribor3m_bin", "age_group"])],
          "q2_error_by_segment")
    write(search_space("q2_cv_grid_results"), "q2_search_space", wrap={"grid": "10.5cm"})

    # ============================== Q3
    write(rd("q3_dataset_summary"), "q3_dataset_summary")
    sp = rd("q3_split_sizes")
    write(sp, "q3_split_sizes", d=1)
    a = rd("q3_audit_table")
    write(a[["column", "role", "type", "n_unique", "n_missing", "min", "median", "max", "skew", "n_extreme_3IQR", "notes"]],
          "q3_audit_table", d=2, wrap={"notes": "4.6cm"})
    write(rd("q3_vif"), "q3_vif", d=1)
    b = rd("q3_best_configurations")
    write(pd.DataFrame({"model": b.model, "selected configuration": b.best_params, "configs": b.n_configs,
                        "CV RMSE (USD)": pm_int(b.cv_rmse, b.cv_rmse_std), "CV MAE (USD)": b.cv_mae,
                        "CV R²": b.cv_r2, "CV train RMSE": b.cv_train_rmse}), "q3_best_configurations",
          wrap={"selected configuration": "4.5cm"})
    v = rd("q3_validation_metrics")
    write(v[["model", "train_RMSE", "val_MAE", "val_RMSE", "val_R2", "val_RMSE_uncapped", "fit_s"]], "q3_validation_metrics")
    write(rd("q3_regularization_summary").drop(columns=["alpha_grid"]), "q3_regularization_summary", d=4)
    write(rd("q3_coefficients"), "q3_coefficients", d=0)
    ls = rd("q3_lasso_sparsity")
    write(ls[["alpha", "n_nonzero", "cv_rmse", "zeroed_features"]], "q3_lasso_sparsity", d=4, wrap={"zeroed_features": "7cm"})
    write(rd("q3_complexity_tree_depth"), "q3_complexity_tree_depth", d=0)
    write(rd("q3_complexity_poly_degree"), "q3_complexity_poly_degree", d=2)
    write(rd("q3_improvement_experiment"), "q3_improvement_experiment", d=3, wrap={"variant": "3.6cm"})
    r = rd("q3_largest_residuals")
    write(r[["row_id", "ocean_proximity", "median_income", "housing_median_age", "rooms_per_household",
             "population_per_household", "actual", "pred_Random Forest", "resid_Random Forest", "resid_Ridge"]],
          "q3_largest_residuals", d=2)
    write(rd("q3_residuals_by_segment"), "q3_residuals_by_segment", d=0)
    cs = rd("q3_coef_stability")
    write(cs, "q3_coef_stability", d=2)
    write(search_space("q3_cv_grid_results"), "q3_search_space", wrap={"grid": "10.5cm"})
    if (SRC / "q3_test_metrics.csv").exists():
        write(rd("q3_test_metrics"), "q3_test_metrics", d=3)

    # ============================== Q4
    b = rd("q4_best_configurations")
    write(pd.DataFrame({"model": b.model, "selected configuration": b.params, "configs": b.n_configs,
                        "CV Macro-F1": pm(b.cv_macro_f1_mean, b.cv_macro_f1_std), "CV ROC-AUC": b.cv_roc_auc_mean,
                        "CV train Macro-F1": b.train_macro_f1_mean}), "q4_best_configurations",
          wrap={"selected configuration": "6cm"})
    write(rd("q4_tree_criterion"), "q4_tree_criterion", wrap={"best_params": "4.5cm"})
    write(rd("q4_small_tree_summary"), "q4_small_tree_summary")
    write(rd("q4_small_tree_paths"), "q4_small_tree_paths", wrap={"decision_path": "7.2cm"})
    write(rd("q4_rf_sweeps"), "q4_rf_sweeps")
    bc = rd("q4_boosting_curves")
    keep = [n for n in (1, 10, 25, 50, 100, 200, 300, 500) if n in set(bc.n_estimators)]
    write(bc[bc.n_estimators.isin(keep)], "q4_boosting_curves")
    write(rd("q4_model_comparison").drop(columns=["params", "predict_ms_per_1k"]), "q4_model_comparison")
    fi = rd("q4_feature_importance")
    rows = []
    for m, sub in fi.groupby("model", sort=False):
        top = sub.sort_values("perm_roc_auc_rank").head(8)
        rows.append(top.assign(model=m))
    fi = pd.concat(rows)[["model", "feature", "impurity_importance", "impurity_importance_rank", "perm_roc_auc_mean",
                          "perm_roc_auc_rank", "perm_macro_f1_mean"]]
    write(fi, "q4_feature_importance_top8", d=4)
    write(rd("q4_importance_pitfalls").drop(columns=["n_features"]), "q4_importance_pitfalls", d=4)
    write(rd("q4_macro_correlation"), "q4_macro_correlation")
    se = rd("q4_sensitivity")
    write(se[se.sweep != "S2 model seed"], "q4_sensitivity")
    write(rd("q4_sensitivity_seed_summary"), "q4_sensitivity_seed_summary", d=4)
    write(search_space("q4_cv_grid_results"), "q4_search_space", wrap={"grid": "10.5cm"})

    # ============================== Q5
    c = rd("q5_cv_summary")
    write(pd.DataFrame({"model": c.model, "CV Macro-F1": pm(c.cv_macro_f1_mean, c.cv_macro_f1_std),
                        "fold min": c.cv_macro_f1_min, "fold max": c.cv_macro_f1_max,
                        "CV ROC-AUC": pm(c.cv_roc_auc_mean, c.cv_roc_auc_std),
                        "CV PR-AUC": pm(c.cv_pr_auc_mean, c.cv_pr_auc_std),
                        "pooled OOF Macro-F1": c.oof_pooled_macro_f1,
                        "|diff| vs Q2/Q4": c.abs_diff_vs_prior}), "q5_cv_summary")
    write(rd("q5_cv_summary")[["model", "params"]], "q5_candidates", wrap={"params": "11cm"})
    v = rd("q5_validation_metrics")
    write(v[["model", "accuracy", "macro_f1", "roc_auc", "pr_auc", "precision_1", "recall_1", "recall_0",
             "TN", "FP", "FN", "TP", "fit_s", "predict_s"]], "q5_validation_metrics")
    for nm, piv in (("q5_robustness", "q5_robustness_pivot"), ("q5_noise_robustness", "q5_noise_robustness_pivot")):
        rb = rd(nm)
        p = rb.pivot(index="model", columns="severity", values="macro_f1_mean")
        sd = rb.pivot(index="model", columns="severity", values="macro_f1_std")
        out = pd.DataFrame({"model": p.index})
        for col in p.columns:
            out[f"{col:g}"] = [f"{a:.3f}" if b == 0 else f"{a:.3f} ± {b:.3f}" for a, b in zip(p[col], sd[col])]
        write(out, piv)
    write(rd("q5_robustness_summary"), "q5_robustness_summary")
    write(rd("q5_noise_robustness_summary"), "q5_noise_robustness_summary")
    write(rd("q5_robustness_changed_cells"), "q5_robustness_changed_cells")
    write(rd("q5_noise_robustness_changed_cells"), "q5_noise_robustness_changed_cells")
    write(rd("q5_noise_stats"), "q5_noise_stats")
    bt = pd.concat([rd("q5_bootstrap_top2"), rd("q5_bootstrap_all_pairs").query("partition == 'train out-of-fold'")])
    write(bt[["partition", "model_A", "model_B", "n_rows", "B", "observed_diff", "boot_se", "ci95_lo", "ci95_hi",
              "share_diff_le_0", "disagree_rows"]], "q5_bootstrap_top2", d=4)
    ap = rd("q5_bootstrap_all_pairs").query("partition == 'validation'")
    write(ap[["model_A", "model_B", "observed_diff", "ci95_lo", "ci95_hi", "share_diff_le_0", "disagree_rows"]],
          "q5_bootstrap_all_pairs", d=4)
    write(rd("q5_criteria_weights"), "q5_criteria_weights", d=2)
    mc = rd("q5_multicriteria")
    write(mc[["model", "raw_performance", "raw_robustness", "raw_interpretability", "raw_cost",
              "raw_implementation_simplicity", "weighted_score", "rank"]].rename(columns=lambda x: x.replace("raw_", "")),
          "q5_multicriteria_raw")
    write(mc[["model"] + [c for c in mc.columns if c.startswith("norm_")] + ["weighted_score", "rank"]]
          .rename(columns=lambda x: x.replace("norm_", "")), "q5_multicriteria_norm")
    ws = rd("q5_weight_sensitivity")
    write(ws[["analysis", "variation", "normalisation", "winner", "winner_margin"]], "q5_weight_sensitivity")
    wr = rd("q5_weight_sensitivity_random").rename(columns=lambda x: x.replace("win_share_", ""))
    write(wr, "q5_weight_sensitivity_random", d=3, wrap={"weight_distribution": "3.6cm"})
    t = rd("q5_test_metrics")
    write(t[["model", "selected", "accuracy", "macro_f1", "roc_auc", "pr_auc", "precision_1", "recall_1", "f1_1",
             "recall_0", "TN", "FP", "FN", "TP"]], "q5_test_metrics")
    tb = rd("q5_test_bootstrap_top2")
    write(tb[["partition", "model_A", "model_B", "n_rows", "B", "observed_diff", "boot_se", "ci95_lo", "ci95_hi",
              "share_diff_le_0"]], "q5_test_bootstrap_top2", d=4)
    print(f"[report_tables] wrote {len(list(OUT.glob('*.tex')))} tables to {OUT}")


if __name__ == "__main__":
    main()
