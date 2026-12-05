"""Score new applicants with the trained pipeline (used by the Streamlit app).

Usage: python -m src.predict   (scores a few test-set applicants as a demo)

Needs the artifacts created by:
    python -m src.train        -> models/model.joblib
    python -m src.evaluate     -> models/decision_threshold.json
    python -m src.clustering   -> models/segmenter.joblib
"""
import json

import joblib
import numpy as np
import pandas as pd
import shap

from src.clustering import SEGMENTER_PATH
from src.config import ID_COL, TARGET
from src.evaluate import THRESHOLD_PATH
from src.train import MODEL_PATH


def load_artifacts() -> dict:
    """Fitted model, decision threshold (with the costs it came from), segmenter and a SHAP explainer."""
    model = joblib.load(MODEL_PATH)
    decision = json.loads(THRESHOLD_PATH.read_text())
    return {
        "model": model,
        "threshold": decision["threshold"],
        "cost_ratio": decision["cost_fn"] / decision["cost_fp"],
        "segmenter": joblib.load(SEGMENTER_PATH),
        "explainer": shap.TreeExplainer(model.named_steps["model"]),
    }


def score(applicants: pd.DataFrame, artifacts: dict) -> pd.DataFrame:
    """Probability of default, decision and segment for each applicant (raw application rows)."""
    X = applicants.drop(columns=[c for c in (TARGET,) if c in applicants.columns])
    probability = artifacts["model"].predict_proba(X)[:, 1]
    segmenter = artifacts["segmenter"]
    segment = pd.Series(segmenter["pipeline"].predict(X), index=X.index).map(segmenter["names"])
    return pd.DataFrame({
        "probability": probability,
        "decision": np.where(probability >= artifacts["threshold"], "reject", "approve"),
        "segment": segment,
    }, index=X.index)


def _source_feature(column: str, categorical: list) -> str:
    """Original column a model input comes from (one-hot columns map back to their categorical column)."""
    matches = [c for c in categorical if column.startswith(f"{c}_")]
    return max(matches, key=len) if matches else column


def explain(applicant: pd.DataFrame, artifacts: dict, top: int = 10) -> pd.DataFrame:
    """SHAP contributions (log-odds) of the features for ONE applicant, largest first.

    The one-hot columns of a categorical feature are added together (SHAP values are
    additive), so each row is an original feature with its value in readable units.
    """
    assert len(applicant) == 1, "explain() takes a single applicant"
    X = applicant.drop(columns=[c for c in (TARGET,) if c in applicant.columns])
    pre = artifacts["model"].named_steps["pre"]
    Z = pre.transform(X)                                         # model inputs
    readable = pre.named_steps["features"].transform(X)          # same features in original units
    values = artifacts["explainer"].shap_values(Z)[0]

    categorical = list(readable.select_dtypes("object").columns)
    contributions = pd.Series(values, index=Z.columns).groupby(
        [_source_feature(c, categorical) for c in Z.columns]).sum()
    table = pd.DataFrame({
        "feature": contributions.index,
        "value": [readable[f].iloc[0] if f in readable.columns else np.nan for f in contributions.index],
        "contribution": contributions.values,
    })
    table["value"] = table["value"].where(table["value"].notna(), "missing")
    return table.reindex(table["contribution"].abs().sort_values(ascending=False).index).head(top).reset_index(drop=True)


def base_log_odds(artifacts: dict) -> float:
    """Average model output (log-odds) that the SHAP contributions start from."""
    return float(np.ravel(artifacts["explainer"].expected_value)[0])


def main():
    from src.data import load_application_train, split_train_test

    _, test_set = split_train_test(load_application_train())
    artifacts = load_artifacts()
    sample = test_set.sample(5, random_state=0)
    result = score(sample, artifacts).assign(actual=sample[TARGET].values)
    result.index = sample[ID_COL].values
    print(result.round(3).to_string())

    first = sample.iloc[[0]]
    print(f"\nWhy applicant {first[ID_COL].iloc[0]} gets {result['probability'].iloc[0]:.1%}:")
    print(explain(first, artifacts).round(3).to_string(index=False))


if __name__ == "__main__":
    main()
