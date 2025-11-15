"""Placeholder probabilistic circuit / SPN model."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from .base import BaseRiskModel


class ProbabilisticCircuitSPN(BaseRiskModel):
    """Stub for a Sum-Product Network based probabilistic circuit."""

    def __init__(self, *args: object, **kwargs: object) -> None:
        self._unimplemented = True

    def fit(self, X: np.ndarray, y: np.ndarray) -> "ProbabilisticCircuitSPN":
        raise NotImplementedError("TODO: implement SPN training pipeline.")

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        raise NotImplementedError("TODO: implement SPN inference.")

    def predict(self, X: np.ndarray) -> np.ndarray:
        raise NotImplementedError("TODO: implement SPN predictions.")

    def save(self, path: Path) -> None:
        raise NotImplementedError("TODO: implement SPN serialization.")

    @classmethod
    def load(cls, path: Path) -> "ProbabilisticCircuitSPN":
        raise NotImplementedError("TODO: implement SPN load.")
