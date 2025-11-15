"""Abstract base classes for risk models."""

from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path

import numpy as np


class BaseRiskModel(ABC):
    """Base interface for credit risk models."""

    @abstractmethod
    def fit(self, X: np.ndarray, y: np.ndarray) -> "BaseRiskModel":
        """Fit the model to the provided training data."""

    @abstractmethod
    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """Return predicted probabilities for the positive class."""

    @abstractmethod
    def predict(self, X: np.ndarray) -> np.ndarray:
        """Return predicted class labels."""

    @abstractmethod
    def save(self, path: Path) -> None:
        """Persist the model to disk."""

    @classmethod
    @abstractmethod
    def load(cls, path: Path) -> "BaseRiskModel":
        """Load a model from disk."""
