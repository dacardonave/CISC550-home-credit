"""Data loading and train/test split.

Developed and explained in notebooks/01_eda.ipynb.
"""
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from src.config import DATA_RAW, ID_COL, RANDOM_STATE, TARGET, TEST_SIZE, TRAIN_FILE

DESCRIPTIONS_FILE = DATA_RAW / "HomeCredit_columns_description.csv"


def optimize_dtypes(df: pd.DataFrame) -> pd.DataFrame:
    """Reduce memory usage by downcasting numeric columns and converting text to category.

    The raw table uses ~560 MB in memory; downcasting cuts that substantially,
    which matters when we later train several models and run cross-validation.
    """
    df = df.copy()
    for col in df.select_dtypes("float").columns:
        df[col] = pd.to_numeric(df[col], downcast="float")
    for col in df.select_dtypes("integer").columns:
        df[col] = pd.to_numeric(df[col], downcast="integer")
    for col in df.select_dtypes("object").columns:
        df[col] = df[col].astype("category")
    return df


def load_application_train(path=TRAIN_FILE, nrows=None, optimize=True) -> pd.DataFrame:
    """Load the main Home Credit application table (one row per loan application)."""
    df = pd.read_csv(path, nrows=nrows)
    if df[ID_COL].duplicated().any():
        raise ValueError(f"Duplicated {ID_COL} values found in {path}")
    return optimize_dtypes(df) if optimize else df


def load_column_descriptions(path=DESCRIPTIONS_FILE) -> pd.DataFrame:
    """Return the data dictionary for the application table, indexed by column name."""
    desc = pd.read_csv(path, encoding="latin1")
    desc = desc[desc["Table"].str.startswith("application")]
    return desc.set_index("Row")[["Description", "Special"]]


def split_train_test(df: pd.DataFrame, test_size=TEST_SIZE, random_state=RANDOM_STATE):
    """Stratified train/test split.

    Stratifying on the target keeps the ~8% default rate identical in both sets.
    The test set is set aside before any exploration to avoid data snooping bias.
    """
    return train_test_split(
        df, test_size=test_size, stratify=df[TARGET], random_state=random_state
    )
