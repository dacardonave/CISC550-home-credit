"""Final model training (developed and explained in 03_modeling.ipynb).

Usage: python -m src.train

Cross-validates the final pipeline (preprocessing + LightGBM) on the training set,
refits it on the whole training set and saves it to models/model.joblib, with a
summary in models/model_info.json and the out-of-fold scores of the training rows
in models/oof_scores.joblib. The test set is not used here: it is kept for
the final evaluation (05_evaluation.ipynb / src/evaluate.py).
"""
import json
import time

import joblib
import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import Pipeline

from src.config import MODELS, RANDOM_STATE, TARGET
from src.data import load_application_train, split_train_test
from src.preprocessing import build_preprocessor

MODEL_PATH = MODELS / "model.joblib"
INFO_PATH = MODELS / "model_info.json"
OOF_PATH = MODELS / "oof_scores.joblib"
N_FOLDS = 5

# Chosen in 03_modeling.ipynb, section 10 (randomized search with 5-fold CV)
FINAL_PARAMS = {
    "learning_rate": 0.02,
    "n_estimators": 1767,
    "num_leaves": 20,
    "min_child_samples": 837,
    "subsample": 0.8139,
    "subsample_freq": 1,
    "colsample_bytree": 0.4519,
    "reg_alpha": 0.0021,
    "reg_lambda": 0.0105,
}


def cv_folds() -> StratifiedKFold:
    """The folds used to compare every model in 03_modeling.ipynb."""
    return StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=RANDOM_STATE)


def build_model(n_jobs=2) -> Pipeline:
    """Unfitted final pipeline: preprocessing + LightGBM with the tuned hyperparameters."""
    model = LGBMClassifier(**FINAL_PARAMS, n_jobs=n_jobs, random_state=RANDOM_STATE, verbose=-1)
    return Pipeline([("pre", build_preprocessor()), ("model", model)])


def top_decile_lift(y, scores) -> float:
    """Default rate among the 10% highest scores, divided by the overall default rate."""
    y, scores = np.asarray(y), np.asarray(scores)
    return y[scores >= np.quantile(scores, 0.9)].mean() / y.mean()


def cross_validate_model(model, X, y, n_jobs=5):
    """Out-of-fold probabilities and metrics (mean and std over the folds)."""
    scores = cross_val_predict(model, X, y, cv=cv_folds(), method="predict_proba", n_jobs=n_jobs)[:, 1]
    roc, pr = [], []
    for _, val_idx in cv_folds().split(X, y):
        roc.append(roc_auc_score(y.iloc[val_idx], scores[val_idx]))
        pr.append(average_precision_score(y.iloc[val_idx], scores[val_idx]))
    metrics = {
        "roc_auc": float(np.mean(roc)), "roc_auc_std": float(np.std(roc)),
        "pr_auc": float(np.mean(pr)), "pr_auc_std": float(np.std(pr)),
        "lift_top10": float(top_decile_lift(y, scores)),
    }
    return pd.Series(scores, index=y.index), metrics


def main():
    df = load_application_train()
    train_set, _ = split_train_test(df)          # the test set is not touched here
    X_train, y_train = train_set.drop(columns=TARGET), train_set[TARGET]
    print(f"Training set: {X_train.shape} | default rate {y_train.mean():.2%}")

    start = time.time()
    oof_scores, metrics = cross_validate_model(build_model(), X_train, y_train)
    print(f"{N_FOLDS}-fold CV ({time.time() - start:.0f} s): "
          f"ROC-AUC {metrics['roc_auc']:.4f} ± {metrics['roc_auc_std']:.4f} | "
          f"PR-AUC {metrics['pr_auc']:.4f} ± {metrics['pr_auc_std']:.4f} | "
          f"top-decile lift {metrics['lift_top10']:.2f}x")

    model = build_model().fit(X_train, y_train)
    MODELS.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, MODEL_PATH)
    # Out-of-fold scores of the training rows: used to choose the decision threshold
    # without looking at the test set (05_evaluation.ipynb)
    joblib.dump(oof_scores, OOF_PATH)
    INFO_PATH.write_text(json.dumps({
        "model": "LightGBM",
        "params": FINAL_PARAMS,
        "n_train": len(y_train),
        "n_features": len(model.named_steps["pre"].named_steps["columns"].get_feature_names_out()),
        "cv": metrics,
    }, indent=2))
    print("Saved", ", ".join(str(p.relative_to(MODELS.parent)) for p in (MODEL_PATH, INFO_PATH, OOF_PATH)))


if __name__ == "__main__":
    main()
