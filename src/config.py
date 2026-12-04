"""Global configuration shared by every experiment script (CENG 463 take-home)."""
from pathlib import Path

SEED = 42                     # single global seed used for splits, CV shuffling and models
ROOT = Path(__file__).resolve().parents[1]
DATA_RAW = ROOT / "data" / "raw"
SPLITS = ROOT / "data" / "splits"
TABLES = ROOT / "results" / "tables"
FIGURES = ROOT / "results" / "figures"
for _p in (SPLITS, TABLES, FIGURES):
    _p.mkdir(parents=True, exist_ok=True)

# ---------------- Classification: UCI Bank Marketing (bank-additional-full) ----------------
BANK_FILE = DATA_RAW / "bank-additional-full.csv"
BANK_TARGET = "y"
# `duration` (last-call length) is only known after the call ends and almost determines y.
# It is EXCLUDED from all real models and used only in the explicit leakage demonstration (Q1d).
BANK_LEAKY = ["duration"]
BANK_NUMERIC = ["age", "campaign", "pdays", "previous", "emp.var.rate",
                "cons.price.idx", "cons.conf.idx", "euribor3m", "nr.employed"]
BANK_CATEGORICAL = ["job", "marital", "education", "default", "housing", "loan",
                    "contact", "month", "day_of_week", "poutcome"]
PDAYS_SENTINEL = 999          # "client was not previously contacted"

# Partition fractions (train / validation / test)
TRAIN_FRAC, VAL_FRAC, TEST_FRAC = 0.60, 0.20, 0.20
CV_FOLDS = 5

# ---------------- Regression: California Housing (1990 census, StatLib / Geron version) ----------------
HOUSING_FILE = DATA_RAW / "housing.csv"
HOUSING_TARGET = "median_house_value"
HOUSING_NUMERIC = ["longitude", "latitude", "housing_median_age", "total_rooms", "total_bedrooms",
                   "population", "households", "median_income"]
HOUSING_CATEGORICAL = ["ocean_proximity"]
HOUSING_COUNT_COLS = ["total_rooms", "total_bedrooms", "population", "households"]   # block totals
HOUSING_RATIO_COLS = ["rooms_per_household", "bedrooms_per_room", "population_per_household"]
HOUSING_TARGET_CAP = 500001   # target is right-censored at this value in the census release
HOUSING_N_STRATA = 10         # split is stratified on target deciles
