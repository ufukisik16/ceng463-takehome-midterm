"""Leakage-safe preprocessing. Every transformer here is placed INSIDE an sklearn Pipeline,
so it is fitted only on the training data (or the training folds during cross-validation)."""
import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler

from . import config as C


class PdaysSentinel(BaseEstimator, TransformerMixin):
    """Recode pdays == 999 ("never contacted") as missing so it is not treated as a
    real distance of 999 days. Stateless: learns nothing from data."""

    def __init__(self, col: str = "pdays", sentinel: int = C.PDAYS_SENTINEL):
        self.col, self.sentinel = col, sentinel

    def fit(self, X, y=None):
        self.feature_names_in_ = np.asarray(X.columns, dtype=object)
        return self

    def transform(self, X):
        X = X.copy()
        X[self.col] = X[self.col].where(X[self.col] != self.sentinel, np.nan)
        return X

    def get_feature_names_out(self, input_features=None):
        return self.feature_names_in_ if input_features is None else np.asarray(input_features)


def numeric_pipe(scale: bool = True) -> Pipeline:
    # median imputation + a missing-indicator column (only pdays has missing after recoding)
    steps = [("impute", SimpleImputer(strategy="median", add_indicator=True))]
    if scale:
        steps.append(("scale", StandardScaler()))
    return Pipeline(steps)


def categorical_onehot() -> OneHotEncoder:
    # "unknown" is kept as its own category (it is informative, e.g. default=unknown);
    # categories never seen in training are encoded as all-zeros at prediction time.
    return OneHotEncoder(handle_unknown="ignore", sparse_output=False)


def build_categorical_nb_preprocessor(n_bins: int = 5, numeric=None, categorical=None):
    """Representation for CategoricalNB: every feature becomes a non-negative integer code.
    Numerics: median impute -> quantile binning (bin edges learned on training data only).
    Categoricals: ordinal codes; a level unseen in training -> NaN -> most-frequent training level."""
    from sklearn.preprocessing import KBinsDiscretizer
    numeric = numeric if numeric is not None else C.BANK_NUMERIC
    categorical = categorical if categorical is not None else C.BANK_CATEGORICAL
    num = Pipeline([("impute", SimpleImputer(strategy="median", add_indicator=True)),
                    ("bin", KBinsDiscretizer(n_bins=n_bins, encode="ordinal", strategy="quantile",
                                             quantile_method="averaged_inverted_cdf"))])
    cat = Pipeline([("ord", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=np.nan)),
                    ("impute", SimpleImputer(strategy="most_frequent"))])
    ct = ColumnTransformer([("num", num, numeric), ("cat", cat, categorical)],
                           verbose_feature_names_out=False)
    return Pipeline([("pdays", PdaysSentinel()), ("ct", ct)])


def build_preprocessor(kind: str = "linear", numeric=None, categorical=None):
    """kind:
    - 'linear' : impute + scale numerics, one-hot categoricals   (LogReg, k-NN, GaussianNB)
    - 'tree'   : impute numerics (no scaling), one-hot categoricals (trees / ensembles)
    - 'ordinal': impute numerics, ordinal-encode categoricals (compact tree input)
    """
    numeric = numeric if numeric is not None else C.BANK_NUMERIC
    categorical = categorical if categorical is not None else C.BANK_CATEGORICAL
    if kind == "linear":
        num, cat = numeric_pipe(scale=True), categorical_onehot()
    elif kind == "tree":
        num, cat = numeric_pipe(scale=False), categorical_onehot()
    elif kind == "ordinal":
        num = numeric_pipe(scale=False)
        cat = OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1)
    else:
        raise ValueError(kind)
    ct = ColumnTransformer([("num", num, numeric), ("cat", cat, categorical)],
                           verbose_feature_names_out=False)
    steps = [("pdays", PdaysSentinel())] if "pdays" in numeric else []
    return Pipeline(steps + [("ct", ct)])


# ---------------------------------------------------------------- Regression: California Housing
class HousingFeatures(BaseEstimator, TransformerMixin):
    """Optional ROW-WISE feature construction (stateless, learns nothing from data):
    - ratios=True     : rooms_per_household, bedrooms_per_room, population_per_household
    - log_counts=True : log1p of the block totals (and of the two per-household ratios, if present)
    Used only in the Q3 controlled improvement experiment; the baseline uses neither."""

    def __init__(self, ratios: bool = False, log_counts: bool = False):
        self.ratios, self.log_counts = ratios, log_counts

    def fit(self, X, y=None):
        self.feature_names_in_ = np.asarray(X.columns, dtype=object)
        return self

    def transform(self, X):
        X = X.copy()
        if self.ratios:
            X["rooms_per_household"] = X["total_rooms"] / X["households"]
            X["bedrooms_per_room"] = X["total_bedrooms"] / X["total_rooms"]
            X["population_per_household"] = X["population"] / X["households"]
        if self.log_counts:
            cols = C.HOUSING_COUNT_COLS + (["rooms_per_household", "population_per_household"]
                                           if self.ratios else [])
            for c in cols:
                X[c] = np.log1p(X[c])
        return X


def build_housing_preprocessor(scale: bool = True, ratios: bool = False, log_counts: bool = False):
    """Numerics: median imputation (total_bedrooms has missing values) [+ standard scaling].
    ocean_proximity: one-hot with the first level ('<1H OCEAN') dropped as reference, so that
    OLS coefficients are identifiable; a level unseen in training is encoded as the reference."""
    numeric = C.HOUSING_NUMERIC + (C.HOUSING_RATIO_COLS if ratios else [])
    num_steps = [("impute", SimpleImputer(strategy="median"))]
    if scale:
        num_steps.append(("scale", StandardScaler()))
    cat = OneHotEncoder(drop="first", handle_unknown="ignore", sparse_output=False)
    ct = ColumnTransformer([("num", Pipeline(num_steps), numeric), ("cat", cat, C.HOUSING_CATEGORICAL)],
                           verbose_feature_names_out=False)
    return Pipeline([("feat", HousingFeatures(ratios=ratios, log_counts=log_counts)), ("ct", ct)])
