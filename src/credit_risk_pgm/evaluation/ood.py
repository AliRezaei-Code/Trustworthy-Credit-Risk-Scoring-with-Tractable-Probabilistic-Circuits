"""Out-of-distribution evaluation helpers."""

from __future__ import annotations

import numpy as np
from sklearn.metrics import roc_auc_score

from ..models.pc_spn import ProbabilisticCircuitSPN


def log_likelihood_scores_pc(pc_model: ProbabilisticCircuitSPN, X: np.ndarray) -> np.ndarray:
    """Return log-likelihood scores from a probabilistic circuit model."""

    return pc_model.log_likelihood(X)


def evaluate_ood_separation(in_scores: np.ndarray, out_scores: np.ndarray) -> dict[str, float]:
    """Evaluate separation between in-distribution and out-of-distribution scores."""

    in_scores = np.asarray(in_scores).reshape(-1)
    out_scores = np.asarray(out_scores).reshape(-1)
    labels = np.concatenate(
        [np.ones_like(in_scores, dtype=int), np.zeros_like(out_scores, dtype=int)]
    )
    scores = np.concatenate([in_scores, out_scores])

    metrics = {
        "auroc": roc_auc_score(labels, scores),
        "in_mean": float(in_scores.mean()),
        "out_mean": float(out_scores.mean()),
        "in_std": float(in_scores.std(ddof=0)),
        "out_std": float(out_scores.std(ddof=0)),
    }
    return metrics
