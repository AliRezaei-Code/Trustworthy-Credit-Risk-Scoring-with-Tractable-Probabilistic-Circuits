"""Probabilistic circuit / SPN model built with spflow."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import joblib
import numpy as np

from .base import BaseRiskModel

LOGGER = logging.getLogger(__name__)

try:  # pragma: no cover - exercised only when spflow is installed
    from spn.algorithms.Inference import log_likelihood
    from spn.algorithms.LearnSPN import learn_parametric
    from spn.structure.Base import Context
    from spn.structure.leaves.parametric.Parametric import Categorical
except ImportError:  # pragma: no cover - gracefully handled at runtime
    Context = None
    Categorical = None
    log_likelihood = None
    learn_parametric = None
    SPFLOW_AVAILABLE = False
else:
    SPFLOW_AVAILABLE = True


@dataclass
class QuantileDiscretizer:
    """Simple quantile-based discretizer with per-feature bin edges."""

    n_bins: int = 10

    def __post_init__(self) -> None:
        self.bin_edges_: list[np.ndarray] | None = None

    def fit(self, X: np.ndarray) -> "QuantileDiscretizer":
        edges: list[np.ndarray] = []
        quantiles = np.linspace(0.0, 1.0, self.n_bins + 1)
        for col in range(X.shape[1]):
            data = X[:, col]
            if np.allclose(data, data[0]):
                edges.append(np.array([-np.inf, np.inf]))
                continue
            q = np.quantile(data, quantiles)
            q[0] = -np.inf
            q[-1] = np.inf
            edges.append(q)
        self.bin_edges_ = edges
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        if self.bin_edges_ is None:
            raise RuntimeError("Discretizer must be fitted before calling transform.")

        X = np.asarray(X)
        transformed = np.zeros_like(X, dtype=int)
        for idx, edges in enumerate(self.bin_edges_):
            bins = edges[1:-1]
            transformed[:, idx] = np.digitize(X[:, idx], bins=bins, right=False)
        return transformed

    def fit_transform(self, X: np.ndarray) -> np.ndarray:
        return self.fit(X).transform(X)


class ProbabilisticCircuitSPN(BaseRiskModel):
    """Probabilistic circuit leveraging spflow Sum-Product Networks."""

    def __init__(
        self,
        *,
        num_bins: int = 10,
        min_instances_slice: int = 200,
        random_state: int = 42,
    ) -> None:
        self.num_bins = num_bins
        self.min_instances_slice = min_instances_slice
        self.random_state = random_state

        self.discretizer: QuantileDiscretizer | None = None
        self._spn: Any | None = None
        self._n_features: int | None = None

    def fit(self, X: np.ndarray, y: np.ndarray) -> "ProbabilisticCircuitSPN":
        """Fit an SPN on discretized features and binary target."""

        self._ensure_spflow()
        X = np.asarray(X, dtype=float)
        y_vec = np.asarray(y, dtype=int).reshape(-1, 1)

        self.discretizer = QuantileDiscretizer(self.num_bins)
        X_disc = self.discretizer.fit_transform(X)
        dataset = np.hstack([X_disc, y_vec])
        self._n_features = X_disc.shape[1]

        ds_context = Context(parametric_types=[Categorical] * dataset.shape[1])  # type: ignore[arg-type]
        ds_context.add_domains(dataset)

        LOGGER.info(
            "Fitting SPN with %d features (discretized bins=%d)",
            self._n_features,
            self.num_bins,
        )

        self._spn = learn_parametric(
            dataset,
            ds_context,
            min_instances_slice=self.min_instances_slice,
        )
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """Compute P(y=1 | x) via SPN inference."""

        log_prob_pos = self._joint_log_prob(X, target_value=1)
        log_prob_neg = self._joint_log_prob(X, target_value=0)
        log_norm = np.logaddexp(log_prob_pos, log_prob_neg)
        prob_pos = np.exp(log_prob_pos - log_norm)
        prob_neg = np.exp(log_prob_neg - log_norm)
        return np.vstack([prob_neg, prob_pos]).T

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Predict class labels."""

        return (self.predict_proba(X)[:, 1] >= 0.5).astype(int)

    def save(self, path: Path) -> None:
        """Serialize the SPN, discretizer, and configuration."""

        if self._spn is None or self.discretizer is None or self._n_features is None:
            raise RuntimeError("Model must be fitted before saving.")

        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "spn": self._spn,
            "discretizer": self.discretizer,
            "config": {
                "num_bins": self.num_bins,
                "min_instances_slice": self.min_instances_slice,
                "random_state": self.random_state,
            },
            "n_features": self._n_features,
        }
        joblib.dump(payload, path)

    @classmethod
    def load(cls, path: Path) -> "ProbabilisticCircuitSPN":
        """Load a serialized SPN model."""

        if not SPFLOW_AVAILABLE:
            raise ImportError("spflow must be installed to load ProbabilisticCircuitSPN.")

        payload = joblib.load(path)
        model = cls(**payload["config"])
        model._spn = payload["spn"]
        model.discretizer = payload["discretizer"]
        model._n_features = payload["n_features"]
        return model

    def log_likelihood(self, X: np.ndarray) -> np.ndarray:
        """Return log P(X) by marginalizing over the target variable."""

        log_prob_pos = self._joint_log_prob(X, target_value=1)
        log_prob_neg = self._joint_log_prob(X, target_value=0)
        return np.logaddexp(log_prob_pos, log_prob_neg)

    def _joint_log_prob(self, X: np.ndarray, target_value: int) -> np.ndarray:
        self._ensure_spflow()
        if self._spn is None or self.discretizer is None:
            raise RuntimeError("Model must be fitted before inference.")

        X = np.asarray(X, dtype=float)
        X_disc = self.discretizer.transform(X)
        target_col = np.full((X.shape[0], 1), target_value, dtype=int)
        data = np.hstack([X_disc, target_col]).astype(float)
        log_probs = log_likelihood(self._spn, data)
        return log_probs.reshape(-1)

    @staticmethod
    def _ensure_spflow() -> None:
        if not SPFLOW_AVAILABLE:
            raise ImportError(
                "spflow is required for ProbabilisticCircuitSPN. Please install spflow."
            )
