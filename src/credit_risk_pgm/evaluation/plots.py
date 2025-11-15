"""Plotting utilities for model diagnostics."""

from __future__ import annotations

from typing import Optional

import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import auc, precision_recall_curve, roc_curve


def plot_roc_pr_curves(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    ax_roc: Optional[plt.Axes] = None,
    ax_pr: Optional[plt.Axes] = None,
) -> plt.Figure:
    """Plot ROC and PR curves on provided axes (or create new ones)."""

    prob = _positive_probs(y_prob)
    fpr, tpr, _ = roc_curve(y_true, prob)
    precision, recall, _ = precision_recall_curve(y_true, prob)
    roc_auc = auc(fpr, tpr)
    pr_auc = auc(recall, precision)

    if ax_roc is None or ax_pr is None:
        fig, (ax_roc, ax_pr) = plt.subplots(1, 2, figsize=(10, 4))
    else:
        fig = ax_roc.figure

    ax_roc.plot(fpr, tpr, label=f"ROC AUC = {roc_auc:.3f}")
    ax_roc.plot([0, 1], [0, 1], linestyle="--", color="gray")
    ax_roc.set_xlabel("False Positive Rate")
    ax_roc.set_ylabel("True Positive Rate")
    ax_roc.set_title("ROC Curve")
    ax_roc.legend()

    ax_pr.plot(recall, precision, label=f"PR AUC = {pr_auc:.3f}")
    ax_pr.set_xlabel("Recall")
    ax_pr.set_ylabel("Precision")
    ax_pr.set_title("Precision-Recall Curve")
    ax_pr.legend()

    fig.tight_layout()
    return fig


def plot_calibration_curve(
    mean_pred: np.ndarray,
    frac_pos: np.ndarray,
    ax: Optional[plt.Axes] = None,
) -> plt.Figure:
    """Plot calibration curve data."""

    if ax is None:
        fig, ax = plt.subplots(figsize=(5, 5))
    else:
        fig = ax.figure

    ax.plot([0, 1], [0, 1], linestyle="--", color="gray", label="Perfect")
    ax.plot(mean_pred, frac_pos, marker="o", label="Model")
    ax.set_xlabel("Mean Predicted Probability")
    ax.set_ylabel("Fraction of Positives")
    ax.set_title("Calibration Curve")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.legend()
    fig.tight_layout()
    return fig


def _positive_probs(y_prob: np.ndarray) -> np.ndarray:
    if y_prob.ndim == 1:
        return y_prob
    if y_prob.ndim == 2 and y_prob.shape[1] >= 2:
        return y_prob[:, 1]
    raise ValueError("y_prob must be 1-D or have at least 2 columns for probabilities.")
