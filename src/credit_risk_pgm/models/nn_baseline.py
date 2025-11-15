"""Placeholder neural network baseline."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from .base import BaseRiskModel


class NNBaseline(BaseRiskModel):
    """Stub for a PyTorch-based neural network baseline."""

    def __init__(self, *args: object, **kwargs: object) -> None:
        self._unimplemented = True

    def fit(self, X: np.ndarray, y: np.ndarray) -> "NNBaseline":
        raise NotImplementedError("TODO: implement NN baseline training with PyTorch.")

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        raise NotImplementedError("TODO: implement NN baseline predict_proba.")

    def predict(self, X: np.ndarray) -> np.ndarray:
        raise NotImplementedError("TODO: implement NN baseline predict.")

    def save(self, path: Path) -> None:
        raise NotImplementedError("TODO: implement NN baseline save.")

    @classmethod
    def load(cls, path: Path) -> "NNBaseline":
        raise NotImplementedError("TODO: implement NN baseline load.")
