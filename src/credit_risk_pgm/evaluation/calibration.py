"""Calibration utilities."""

from __future__ import annotations

import numpy as np
from sklearn.calibration import calibration_curve


def calibration_curve_data(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    n_bins: int = 10,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return the data required to plot a calibration curve."""

    prob = _positive_probs(y_prob)
    frac_pos, mean_pred = calibration_curve(
        y_true, prob, n_bins=n_bins, strategy="uniform"
    )
    counts = _bin_counts(prob, n_bins)
    return mean_pred, frac_pos, counts


def expected_calibration_error(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    n_bins: int = 10,
) -> float:
    """Compute the expected calibration error (ECE)."""

    prob = _positive_probs(y_prob)
    bin_edges = np.linspace(0.0, 1.0, n_bins + 1)
    bin_ids = np.digitize(prob, bin_edges[1:-1], right=True)

    ece = 0.0
    total = len(prob)
    for bin_idx in range(n_bins):
        mask = bin_ids == bin_idx
        if not np.any(mask):
            continue
        conf = prob[mask].mean()
        acc = y_true[mask].mean()
        weight = mask.sum() / total
        ece += weight * abs(acc - conf)
    return float(ece)


def _positive_probs(y_prob: np.ndarray) -> np.ndarray:
    if y_prob.ndim == 1:
        return y_prob
    if y_prob.ndim == 2 and y_prob.shape[1] >= 2:
        return y_prob[:, 1]
    raise ValueError("y_prob must be 1-D or have at least 2 columns for probabilities.")


def _bin_counts(prob: np.ndarray, n_bins: int) -> np.ndarray:
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    bin_ids = np.digitize(prob, edges[1:-1], right=True)
    return np.bincount(bin_ids, minlength=n_bins)
