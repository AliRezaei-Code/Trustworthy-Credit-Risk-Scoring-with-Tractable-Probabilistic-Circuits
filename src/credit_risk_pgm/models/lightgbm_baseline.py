"""LightGBM baseline model."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import joblib
import numpy as np
from lightgbm import LGBMClassifier

from .base import BaseRiskModel


class LightGBMBaseline(BaseRiskModel):
    """Wrapper around lightgbm's LGBMClassifier."""

    def __init__(
        self,
        *,
        random_state: int = 42,
        n_estimators: int = 500,
        learning_rate: float = 0.05,
        num_leaves: int = 64,
        **kwargs: Any,
    ) -> None:
        params = dict(
            objective="binary",
            n_estimators=n_estimators,
            learning_rate=learning_rate,
            num_leaves=num_leaves,
            random_state=random_state,
        )
        params.update(kwargs)
        self.model = LGBMClassifier(**params)

    def fit(self, X: np.ndarray, y: np.ndarray) -> "LightGBMBaseline":
        self.model.fit(X, y)
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        return self.model.predict_proba(X)

    def predict(self, X: np.ndarray) -> np.ndarray:
        proba = self.predict_proba(X)
        return (proba[:, 1] >= 0.5).astype(int)

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self.model, path)

    @classmethod
    def load(cls, path: Path) -> "LightGBMBaseline":
        model = joblib.load(path)
        instance = cls()
        instance.model = model
        return instance
