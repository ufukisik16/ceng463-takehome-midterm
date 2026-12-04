"""Question 5 (d) - judgment inputs for the multi-criteria selection table.

EVERYTHING IN THIS FILE IS A DESIGN DECISION FOR UFUK TO SET AND JUSTIFY IN THE REPORT.
Provenance: the values below were first written by Claude (LLM) as placeholders so the pipeline could run;
Ufuk adopted them unchanged as final on 2026-12-03 (justification: Ufuk, in the report).

How the table is built (src/q5_model_selection.py):
  * performance   : 5-fold CV Macro-F1 mean on TRAIN                         (measured, higher = better)
  * robustness    : mean Macro-F1 retention (corrupted / clean) on VALIDATION, missing-client-fields scenario
                    (measured, higher = better)
  * cost          : mean of log10(fit seconds) and log10(predict seconds)    (measured, lower = better)
  * interpretability          : ordinal judgment score 1-5               (higher = more interpretable)
  * implementation_simplicity : ordinal judgment score 1-5               (higher = simpler to build/maintain)
Each criterion is rescaled to [0, 1] across the candidates (min-max; a rank-based variant is used in the
sensitivity analysis), multiplied by its weight, and summed.

Selection rule (frozen before the test run): highest weighted score under WEIGHTS;
ties broken by higher CV Macro-F1.

Set CONFIRMED = True only after the scores and weights are final. `--final-test` refuses to run otherwise,
and it refuses to run if this file changes after the freeze record was written.
"""

CONFIRMED = True   # confirmed by Ufuk 2026-12-03: placeholder scores and weights below adopted as final

# Weights are renormalised to sum to 1.
WEIGHTS = {
    "performance": 0.40,
    "robustness": 0.20,
    "interpretability": 0.15,
    "cost": 0.15,
    "implementation_simplicity": 0.10,
}

# Ordinal judgment scores, 1 (worst) .. 5 (best).
INTERPRETABILITY = {
    "Logistic Regression": 5,
    "Categorical NB": 4,
    "Random Forest": 1,
    "AdaBoost": 2,
    "Gradient Boosting": 2,
}

IMPLEMENTATION_SIMPLICITY = {
    "Logistic Regression": 5,
    "Categorical NB": 4,
    "Random Forest": 4,
    "AdaBoost": 3,
    "Gradient Boosting": 3,
}
