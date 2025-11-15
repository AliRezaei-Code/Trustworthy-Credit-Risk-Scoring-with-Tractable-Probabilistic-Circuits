"""Plotting stubs for ROC/PR and calibration curves."""

from __future__ import annotations

from typing import Optional

import matplotlib.pyplot as plt
import numpy as np


def plot_roc_pr_curves(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    ax_roc: Optional[plt.Axes] = None,
    ax_pr: Optional[plt.Axes] = None,
) -> plt.Figure:
    """TODO: plot ROC and PR curves."""

    raise NotImplementedError("TODO: implement ROC/PR plotting.")


def plot_calibration_curve(
    mean_pred: np.ndarray,
    frac_pos: np.ndarray,
    ax: Optional[plt.Axes] = None,
) -> plt.Figure:
    """TODO: plot calibration curve."""

    raise NotImplementedError("TODO: implement calibration plotting.")
