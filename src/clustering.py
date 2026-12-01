"""PCA and K-means segmentation (developed and explained in 04_pca_clustering.ipynb).

Both are unsupervised: they never see TARGET. The default rate is only used
afterwards, to describe the segments.
"""
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler

from src.config import RANDOM_STATE
from src.preprocessing import build_preprocessor

# Applicant profile used for segmentation: who the applicant is and what they ask for.
# The external credit scores (EXT_SOURCE_*) are deliberately left out, so the segments
# are not built from risk scores.
PROFILE_FEATURES = [
    "AGE_YEARS", "AMT_INCOME_TOTAL", "AMT_CREDIT", "ANNUITY_INCOME_RATIO", "CREDIT_TERM",
    "YEARS_EMPLOYED", "CNT_FAM_MEMBERS", "DAYS_EMPLOYED_ANOM", "REGION_RATING_CLIENT",
]
N_SEGMENTS = 5


def select_profile(X: pd.DataFrame) -> pd.DataFrame:
    """Keep only the profile columns of the preprocessed matrix."""
    return X[PROFILE_FEATURES]


def _profile_names(transformer, input_features):
    # Output column names of the profile selector (a named function, so the pipeline can be saved)
    return PROFILE_FEATURES


def build_pca(n_components=None) -> Pipeline:
    """Unfitted pipeline: preprocessing -> standardization -> PCA.

    Standardization is needed because PCA looks for directions of maximum variance:
    without it, the few columns with a large spread dominate every component.
    """
    return Pipeline([
        ("pre", build_preprocessor()),
        ("std", StandardScaler()),
        ("pca", PCA(n_components=n_components, random_state=RANDOM_STATE)),
    ])


def build_segmenter(n_segments=N_SEGMENTS) -> Pipeline:
    """Unfitted pipeline: preprocessing -> profile columns -> standardization -> K-means."""
    return Pipeline([
        ("pre", build_preprocessor()),
        ("profile", FunctionTransformer(select_profile, feature_names_out=_profile_names)),
        ("std", StandardScaler()),
        ("kmeans", KMeans(n_clusters=n_segments, n_init=10, random_state=RANDOM_STATE)),
    ])


def segment_profile(engineered: pd.DataFrame, segments, y) -> pd.DataFrame:
    """One row per segment: size, default rate and median profile in original units.

    `engineered` is the output of the FeatureBuilder step (readable units: years, currency).
    """
    data = engineered[PROFILE_FEATURES].assign(segment=segments, TARGET=pd.Series(y).values)
    groups = data.groupby("segment")
    table = groups[PROFILE_FEATURES].median()
    table["DAYS_EMPLOYED_ANOM"] = groups["DAYS_EMPLOYED_ANOM"].mean()      # share of pensioner-like rows
    table["CNT_FAM_MEMBERS"] = groups["CNT_FAM_MEMBERS"].mean()
    table.insert(0, "share", groups.size() / len(data))
    table.insert(1, "default_rate", groups["TARGET"].mean())
    return table
