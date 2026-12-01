"""Final evaluation on the test set (developed and explained in 05_evaluation.ipynb).

Usage: python -m src.evaluate   (after python -m src.train)

1. Chooses the decision threshold from misclassification costs, using the out-of-fold
   scores of the training rows (the test set plays no part in this choice).
2. Scores the untouched test set once and reports ROC-AUC, PR-AUC, lift, Brier score
   and the effect of the threshold.
3. Saves the threshold to models/decision_threshold.json (read by the app) and the
   results to reports/test_results.json.
"""
import json

import joblib
import numpy as np
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score

from src.config import MODELS, ROOT, TARGET
from src.data import load_application_train, split_train_test
from src.train import MODEL_PATH, OOF_PATH, top_decile_lift

THRESHOLD_PATH = MODELS / "decision_threshold.json"
RESULTS_PATH = ROOT / "reports" / "test_results.json"

# Misclassification costs, in units of "one good applicant wrongly rejected".
# Approving an applicant who then defaults (false negative) loses part of the loan;
# rejecting a good applicant (false positive) loses only the margin the loan would
# have earned. With a loss of about half the loan and a margin of about a tenth of it,
# a missed defaulter costs roughly 5 times a wrongly rejected applicant.
COST_FN = 5.0
COST_FP = 1.0
THRESHOLD_GRID = np.round(np.arange(0.01, 0.6001, 0.005), 3)


def score_metrics(y, scores) -> dict:
    """Threshold-free metrics of a score."""
    return {
        "roc_auc": float(roc_auc_score(y, scores)),
        "pr_auc": float(average_precision_score(y, scores)),
        "lift_top10": float(top_decile_lift(y, scores)),
        "brier": float(brier_score_loss(y, scores)),
    }


def bootstrap_auc(y, scores, other_scores=None, n_boot=1000, seed=0) -> np.ndarray:
    """ROC-AUC on `n_boot` bootstrap resamples of the rows.

    With `other_scores`, returns the difference AUC(scores) - AUC(other_scores) on the
    same resamples, which measures whether one model is really better than the other.
    """
    y, scores = np.asarray(y), np.asarray(scores)
    rng = np.random.default_rng(seed)
    values = []
    for _ in range(n_boot):
        idx = rng.integers(0, len(y), len(y))
        auc = roc_auc_score(y[idx], scores[idx])
        if other_scores is not None:
            auc -= roc_auc_score(y[idx], np.asarray(other_scores)[idx])
        values.append(auc)
    return np.array(values)


def expected_cost(y, scores, threshold, cost_fn=COST_FN, cost_fp=COST_FP) -> float:
    """Average cost per applicant when rejecting every score >= threshold."""
    y, reject = np.asarray(y), np.asarray(scores) >= threshold
    false_neg = ((~reject) & (y == 1)).sum()     # approved, then defaulted
    false_pos = (reject & (y == 0)).sum()        # rejected, would have repaid
    return float((cost_fn * false_neg + cost_fp * false_pos) / len(y))


def choose_threshold(y, scores, cost_fn=COST_FN, cost_fp=COST_FP, grid=THRESHOLD_GRID) -> float:
    """Threshold of the grid with the lowest expected cost."""
    costs = [expected_cost(y, scores, t, cost_fn, cost_fp) for t in grid]
    return float(grid[int(np.argmin(costs))])


def decision_summary(y, scores, threshold) -> dict:
    """What happens to the applicants when rejecting every score >= threshold."""
    y, reject = np.asarray(y), np.asarray(scores) >= threshold
    caught = (reject & (y == 1)).sum()
    return {
        "threshold": float(threshold),
        "rejection_rate": float(reject.mean()),
        "recall": float(caught / (y == 1).sum()),                      # share of defaulters rejected
        "precision": float(caught / max(reject.sum(), 1)),             # share of rejected who would default
        "default_rate_approved": float(y[~reject].mean()),
        "default_rate_rejected": float(y[reject].mean()) if reject.any() else float("nan"),
        "expected_cost": expected_cost(y, scores, threshold),
    }


def main():
    df = load_application_train()
    train_set, test_set = split_train_test(df)
    y_train = train_set[TARGET]
    X_test, y_test = test_set.drop(columns=TARGET), test_set[TARGET]

    # 1. Threshold from the training out-of-fold scores
    oof = joblib.load(OOF_PATH)
    assert oof.index.equals(y_train.index), "out-of-fold scores do not match the training rows; run python -m src.train"
    threshold = choose_threshold(y_train, oof)

    # 2. One evaluation on the test set
    model = joblib.load(MODEL_PATH)
    scores = model.predict_proba(X_test)[:, 1]
    metrics = score_metrics(y_test, scores)
    auc_boot = bootstrap_auc(y_test, scores)
    metrics["roc_auc_ci95"] = [float(v) for v in np.percentile(auc_boot, [2.5, 97.5])]
    decision = decision_summary(y_test, scores, threshold)

    print(f"Test set: {X_test.shape[0]:,} applicants | default rate {y_test.mean():.2%}")
    print(f"ROC-AUC {metrics['roc_auc']:.4f} (95% CI {metrics['roc_auc_ci95'][0]:.4f}-{metrics['roc_auc_ci95'][1]:.4f}) | "
          f"PR-AUC {metrics['pr_auc']:.4f} | top-decile lift {metrics['lift_top10']:.2f}x | Brier {metrics['brier']:.4f}")
    print(f"Threshold {threshold:.3f} (costs FN:FP = {COST_FN:g}:{COST_FP:g}): reject {decision['rejection_rate']:.1%}, "
          f"catch {decision['recall']:.1%} of defaulters, default rate among approved {decision['default_rate_approved']:.2%}")

    # 3. Save
    THRESHOLD_PATH.write_text(json.dumps({"threshold": threshold, "cost_fn": COST_FN, "cost_fp": COST_FP}, indent=2))
    RESULTS_PATH.write_text(json.dumps({"n_test": len(y_test), "metrics": metrics, "decision": decision}, indent=2))
    print(f"Saved {THRESHOLD_PATH.relative_to(ROOT)} and {RESULTS_PATH.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
