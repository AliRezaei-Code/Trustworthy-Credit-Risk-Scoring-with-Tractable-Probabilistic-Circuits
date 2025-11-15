"""Evaluation metrics."""

from __future__ import annotations

from typing import Any

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)


def classification_metrics(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    thresholds: list[float] | None = None,
) -> dict[str, Any]:
    """Compute ROC/PR AUC and optional threshold metrics."""

    prob = _positive_class_probs(y_prob)
    scores: dict[str, Any] = {
        "roc_auc": roc_auc_score(y_true, prob),
        "pr_auc": average_precision_score(y_true, prob),
    }

    if thresholds:
        threshold_metrics = []
        for thresh in thresholds:
            preds = (prob >= thresh).astype(int)
            threshold_metrics.append(
                {
                    "threshold": thresh,
                    "accuracy": accuracy_score(y_true, preds),
                    "precision": precision_score(y_true, preds, zero_division=0),
                    "recall": recall_score(y_true, preds, zero_division=0),
                    "f1": f1_score(y_true, preds, zero_division=0),
                }
            )
        scores["threshold_metrics"] = threshold_metrics

    return scores


def _positive_class_probs(y_prob: np.ndarray) -> np.ndarray:
    """Ensure predictions are 1-D positive class probabilities."""

    if y_prob.ndim == 1:
        return y_prob
    if y_prob.ndim == 2 and y_prob.shape[1] >= 2:
        return y_prob[:, 1]
    raise ValueError("y_prob must be 1-D or have at least 2 columns for probabilities.")
