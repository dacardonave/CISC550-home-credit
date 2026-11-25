"""Cleaning and feature engineering (developed and explained in 02_preprocessing.ipynb).

`FeatureBuilder` is a scikit-learn transformer, so the exact same steps run in
training (src/train.py) and in the app (src/predict.py). It is fitted on the
training set only: the only thing it learns is which columns are too empty to keep.
"""
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin

from src.config import ID_COL, TARGET

DAYS_EMPLOYED_PLACEHOLDER = 365243

# Time variables stored as negative days -> positive years
DAYS_TO_YEARS = {
    "DAYS_BIRTH": "AGE_YEARS",
    "DAYS_EMPLOYED": "YEARS_EMPLOYED",
    "DAYS_ID_PUBLISH": "YEARS_ID_PUBLISH",
    "DAYS_REGISTRATION": "YEARS_REGISTRATION",
    "DAYS_LAST_PHONE_CHANGE": "YEARS_LAST_PHONE_CHANGE",
}

# Columns where "missing" carries information of its own (see 01_eda.ipynb, section 6)
MISSING_INDICATOR_COLS = ["EXT_SOURCE_1", "EXT_SOURCE_3", "AMT_REQ_CREDIT_BUREAU_YEAR"]

# Structurally missing (no car -> no car age): never dropped, whatever the cutoff
ALWAYS_KEEP = ["OWN_CAR_AGE"]


def drop_redundant_housing(columns) -> list:
    """Return the `_MODE` / `_MEDI` housing columns that duplicate an existing `_AVG` column."""
    columns = set(columns)
    return sorted(
        c for c in columns
        if c.endswith(("_MODE", "_MEDI")) and f"{c[:-5]}_AVG" in columns
    )


def fix_anomalies(df: pd.DataFrame) -> pd.DataFrame:
    """DAYS_EMPLOYED placeholder -> NaN + flag; CODE_GENDER 'XNA' -> NaN."""
    df = df.copy()
    anomaly = df["DAYS_EMPLOYED"] == DAYS_EMPLOYED_PLACEHOLDER
    df["DAYS_EMPLOYED_ANOM"] = anomaly.astype("int8")
    df.loc[anomaly, "DAYS_EMPLOYED"] = np.nan
    df["CODE_GENDER"] = df["CODE_GENDER"].astype(object).replace("XNA", np.nan)
    return df


def convert_days_to_years(df: pd.DataFrame) -> pd.DataFrame:
    """Negative days since the application -> positive years (DAYS_BIRTH -> AGE_YEARS, ...)."""
    df = df.copy()
    for old, new in DAYS_TO_YEARS.items():
        df[new] = -df[old] / 365
    return df.drop(columns=list(DAYS_TO_YEARS))


def add_ratios(df: pd.DataFrame) -> pd.DataFrame:
    """Affordability ratios, which carry more signal than the (redundant) raw amounts."""
    df = df.copy()
    df["CREDIT_INCOME_RATIO"] = df["AMT_CREDIT"] / df["AMT_INCOME_TOTAL"]
    df["ANNUITY_INCOME_RATIO"] = df["AMT_ANNUITY"] / df["AMT_INCOME_TOTAL"]
    df["CREDIT_TERM"] = df["AMT_ANNUITY"] / df["AMT_CREDIT"]
    df["CREDIT_GOODS_RATIO"] = df["AMT_CREDIT"] / df["AMT_GOODS_PRICE"]
    ratio_cols = ["CREDIT_INCOME_RATIO", "ANNUITY_INCOME_RATIO", "CREDIT_TERM", "CREDIT_GOODS_RATIO"]
    df[ratio_cols] = df[ratio_cols].replace([np.inf, -np.inf], np.nan)
    return df


def add_ext_source_features(df: pd.DataFrame) -> pd.DataFrame:
    """Mean of the three external scores (ignoring missing ones)."""
    df = df.copy()
    df["EXT_SOURCE_MEAN"] = df[["EXT_SOURCE_1", "EXT_SOURCE_2", "EXT_SOURCE_3"]].mean(axis=1)
    return df


def add_missing_indicators(df: pd.DataFrame) -> pd.DataFrame:
    """0/1 flags for the columns whose missingness is informative."""
    df = df.copy()
    for col in MISSING_INDICATOR_COLS:
        df[f"{col}_MISSING"] = df[col].isna().astype("int8")
    # One flag for the whole housing block: its columns are missing together
    df["HOUSING_INFO_MISSING"] = df["APARTMENTS_AVG"].isna().astype("int8")
    return df


class FeatureBuilder(BaseEstimator, TransformerMixin):
    """Cleaning + feature engineering as a scikit-learn transformer.

    Parameters
    ----------
    max_missing : columns with a larger share of missing values in the *training*
        data are dropped (except those in ALWAYS_KEEP).
    """

    def __init__(self, max_missing=0.6):
        self.max_missing = max_missing

    def _engineer(self, X):
        X = X.drop(columns=[c for c in (ID_COL, TARGET) if c in X.columns])
        X = X.drop(columns=drop_redundant_housing(X.columns))
        X = fix_anomalies(X)
        X = add_ext_source_features(X)
        X = add_missing_indicators(X)
        X = convert_days_to_years(X)
        return add_ratios(X)

    def fit(self, X, y=None):
        engineered = self._engineer(X)
        missing = engineered.isna().mean()
        self.columns_to_drop_ = sorted(
            c for c in missing[missing > self.max_missing].index if c not in ALWAYS_KEEP
        )
        return self

    def transform(self, X):
        X = self._engineer(X).drop(columns=self.columns_to_drop_)
        # Text columns -> plain object dtype with np.nan, which scikit-learn encoders expect
        for col in X.select_dtypes(["category", "object"]).columns:
            X[col] = X[col].astype(object).where(X[col].notna(), np.nan)
        return X
