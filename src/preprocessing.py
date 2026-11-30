"""The scikit-learn preprocessing pipeline (developed and explained in 02_preprocessing.ipynb).

    raw application table -> FeatureBuilder -> ColumnTransformer -> numeric matrix

Everything is learned from the training data only (column cutoffs, medians, scaling,
categories), so the same fitted pipeline can be applied to new applications.
"""
import re

import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, RobustScaler

from src.features import FeatureBuilder

# Right-skewed money variables: log1p before scaling (see 02_preprocessing.ipynb, section 5)
LOG_COLS = ["AMT_INCOME_TOTAL", "AMT_CREDIT", "AMT_ANNUITY", "AMT_GOODS_PRICE", "CREDIT_INCOME_RATIO"]

# Categories seen in less than this share of the training rows are grouped together
MIN_CATEGORY_FREQ = 0.01


def _onehot_name(feature, category):
    """Name of a one-hot column, e.g. ORGANIZATION_TYPE + 'Industry: type 3' -> ORGANIZATION_TYPE_Industry_type_3.

    Categories contain spaces, colons, slashes and commas. Some libraries (e.g. LightGBM)
    reject such characters in feature names, so anything that is not a letter, digit or
    underscore is replaced.
    """
    clean = re.sub(r"[^0-9A-Za-z_]+", "_", str(category)).strip("_")
    return f"{feature}_{clean}"


# Column selectors. They are evaluated at fit time on the training data, so the
# column groups never have to be maintained by hand.
def _log_columns(X):
    return [c for c in LOG_COLS if c in X.columns]


def _binary_columns(X):
    num = X.select_dtypes("number")
    return [c for c in num.columns if num[c].nunique() <= 2]


def _numeric_columns(X):
    num = X.select_dtypes("number")
    skip = set(_log_columns(X)) | set(_binary_columns(X))
    return [c for c in num.columns if c not in skip]


def _categorical_columns(X):
    return list(X.select_dtypes("object").columns)


def build_preprocessor() -> Pipeline:
    """Unfitted pipeline: feature engineering + imputation + scaling + encoding."""
    log_pipe = Pipeline([
        ("impute", SimpleImputer(strategy="median")),
        ("log", FunctionTransformer(np.log1p, feature_names_out="one-to-one")),
        ("scale", RobustScaler()),
    ])
    numeric_pipe = Pipeline([
        ("impute", SimpleImputer(strategy="median")),
        ("scale", RobustScaler()),
    ])
    binary_pipe = SimpleImputer(strategy="most_frequent")
    categorical_pipe = Pipeline([
        ("impute", SimpleImputer(strategy="constant", fill_value="Missing")),
        ("onehot", OneHotEncoder(
            min_frequency=MIN_CATEGORY_FREQ,
            handle_unknown="infrequent_if_exist",
            feature_name_combiner=_onehot_name,
            sparse_output=False,
        )),
    ])
    columns = ColumnTransformer(
        [
            ("log", log_pipe, _log_columns),
            ("num", numeric_pipe, _numeric_columns),
            ("bin", binary_pipe, _binary_columns),
            ("cat", categorical_pipe, _categorical_columns),
        ],
        verbose_feature_names_out=False,
    ).set_output(transform="pandas")  # keep column names: needed for SHAP / feature importance
    return Pipeline([("features", FeatureBuilder()), ("columns", columns)])
