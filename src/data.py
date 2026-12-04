"""Data loading and the single, fixed train/validation/test partition."""
import json

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from . import config as C


def load_bank_raw() -> pd.DataFrame:
    """Raw file exactly as distributed (used for the audit)."""
    return pd.read_csv(C.BANK_FILE, sep=";")


def load_bank() -> pd.DataFrame:
    """Cleaned modelling frame: exact duplicate rows removed, binary target y in {0,1}.

    Duplicates are removed BEFORE splitting so that an identical row cannot appear in
    both the training and the evaluation partitions.
    """
    df = load_bank_raw().drop_duplicates().reset_index(drop=True)
    df[C.BANK_TARGET] = (df[C.BANK_TARGET] == "yes").astype(int)
    return df


def make_bank_splits(df: pd.DataFrame, seed: int = C.SEED, stratify: bool = True):
    """60/20/20 split -> dict of positional index arrays."""
    y = df[C.BANK_TARGET].values
    idx = np.arange(len(df))
    strat = y if stratify else None
    idx_train, idx_tmp = train_test_split(
        idx, test_size=C.VAL_FRAC + C.TEST_FRAC, random_state=seed, stratify=strat)
    strat_tmp = y[idx_tmp] if stratify else None
    idx_val, idx_test = train_test_split(
        idx_tmp, test_size=C.TEST_FRAC / (C.VAL_FRAC + C.TEST_FRAC),
        random_state=seed, stratify=strat_tmp)
    return {"train": np.sort(idx_train), "val": np.sort(idx_val), "test": np.sort(idx_test)}


def save_splits(splits: dict, name: str = "bank"):
    out = {k: v.tolist() for k, v in splits.items()}
    (C.SPLITS / f"{name}_splits.json").write_text(json.dumps(out))


def load_splits(name: str = "bank") -> dict:
    d = json.loads((C.SPLITS / f"{name}_splits.json").read_text())
    return {k: np.array(v) for k, v in d.items()}


def get_bank_xy(include_leaky: bool = False):
    """Return (X_train, y_train, X_val, y_val, X_test, y_test) from the saved fixed split."""
    df = load_bank()
    sp = load_splits("bank")
    feats = C.BANK_NUMERIC + C.BANK_CATEGORICAL + (C.BANK_LEAKY if include_leaky else [])
    X, y = df[feats], df[C.BANK_TARGET]
    out = []
    for part in ("train", "val", "test"):
        out += [X.iloc[sp[part]].reset_index(drop=True), y.iloc[sp[part]].reset_index(drop=True)]
    return tuple(out)


# ---------------------------------------------------------------- Regression: California Housing
def load_housing_raw() -> pd.DataFrame:
    return pd.read_csv(C.HOUSING_FILE)


def load_housing() -> pd.DataFrame:
    """Modelling frame: exact duplicate rows removed BEFORE splitting (there are none in this file)."""
    return load_housing_raw().drop_duplicates().reset_index(drop=True)


def make_housing_splits(df: pd.DataFrame, seed: int = C.SEED, n_strata: int = C.HOUSING_N_STRATA):
    """60/20/20 split stratified on deciles of the target, so every partition sees the same
    target distribution (incl. the capped tail). Returns positional index arrays."""
    y = df[C.HOUSING_TARGET].values
    strata = pd.qcut(y, n_strata, labels=False, duplicates="drop")
    idx = np.arange(len(df))
    idx_train, idx_tmp = train_test_split(idx, test_size=C.VAL_FRAC + C.TEST_FRAC,
                                          random_state=seed, stratify=strata)
    idx_val, idx_test = train_test_split(idx_tmp, test_size=C.TEST_FRAC / (C.VAL_FRAC + C.TEST_FRAC),
                                         random_state=seed, stratify=strata[idx_tmp])
    return {"train": np.sort(idx_train), "val": np.sort(idx_val), "test": np.sort(idx_test)}


def get_housing_xy():
    """Return (X_train, y_train, X_val, y_val, X_test, y_test) from data/splits/housing_splits.json.
    The original row position is kept as the index so individual residuals can be traced back."""
    df = load_housing()
    sp = load_splits("housing")
    X, y = df[C.HOUSING_NUMERIC + C.HOUSING_CATEGORICAL], df[C.HOUSING_TARGET]
    out = []
    for part in ("train", "val", "test"):
        out += [X.iloc[sp[part]], y.iloc[sp[part]]]
    return tuple(out)
