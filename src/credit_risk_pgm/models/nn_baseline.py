"""Feedforward neural network baseline implemented with PyTorch."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Sequence

import numpy as np

from .base import BaseRiskModel

try:
    import torch
    from torch import nn
    from torch.utils.data import DataLoader, TensorDataset
except ImportError:  # pragma: no cover - exercised only when torch missing
    torch = None
    nn = None
    DataLoader = None
    TensorDataset = None
    TORCH_AVAILABLE = False
else:
    TORCH_AVAILABLE = True

LOGGER = logging.getLogger(__name__)


class _MLP(nn.Module):  # type: ignore[misc]
    """Simple MLP with BatchNorm, ReLU, and Dropout."""

    def __init__(self, input_dim: int, hidden_dims: Sequence[int], dropout: float) -> None:
        super().__init__()
        layers: list[nn.Module] = []
        prev_dim = input_dim
        for hidden_dim in hidden_dims:
            layers.extend(
                [
                    nn.Linear(prev_dim, hidden_dim),
                    nn.BatchNorm1d(hidden_dim),
                    nn.ReLU(),
                    nn.Dropout(dropout),
                ]
            )
            prev_dim = hidden_dim
        layers.append(nn.Linear(prev_dim, 1))
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:  # type: ignore[override]
        logits = self.net(x)
        return logits.squeeze(-1)


class NNBaseline(BaseRiskModel):
    """PyTorch neural network baseline following sklearn-style API."""

    def __init__(
        self,
        *,
        hidden_dims: Sequence[int] = (256, 128),
        dropout: float = 0.2,
        learning_rate: float = 1e-3,
        batch_size: int = 256,
        epochs: int = 20,
        random_state: int = 42,
        weight_decay: float = 0.0,
        device: str | None = None,
    ) -> None:
        self.hidden_dims = tuple(hidden_dims)
        self.dropout = dropout
        self.learning_rate = learning_rate
        self.batch_size = batch_size
        self.epochs = epochs
        self.random_state = random_state
        self.weight_decay = weight_decay
        self.device = device or "cpu"

        self.model: _MLP | None = None
        self.input_dim: int | None = None
        self._fitted = False

    def fit(self, X: np.ndarray, y: np.ndarray) -> "NNBaseline":
        """Train the neural network on the provided data."""

        self._ensure_torch_available()
        assert torch is not None

        torch.manual_seed(self.random_state)
        self.input_dim = X.shape[1]
        self.model = _MLP(self.input_dim, self.hidden_dims, self.dropout)
        self.model.to(self.device)

        dataset = TensorDataset(  # type: ignore[arg-type]
            torch.from_numpy(X.astype(np.float32)),
            torch.from_numpy(y.astype(np.float32)),
        )
        loader = DataLoader(dataset, batch_size=self.batch_size, shuffle=True)

        criterion = nn.BCEWithLogitsLoss()
        optimizer = torch.optim.Adam(
            self.model.parameters(),
            lr=self.learning_rate,
            weight_decay=self.weight_decay,
        )

        self.model.train()
        for epoch in range(1, self.epochs + 1):
            epoch_loss = 0.0
            for batch_X, batch_y in loader:
                batch_X = batch_X.to(self.device)
                batch_y = batch_y.to(self.device)
                optimizer.zero_grad()
                logits = self.model(batch_X)
                loss = criterion(logits, batch_y)
                loss.backward()
                optimizer.step()
                epoch_loss += loss.item() * batch_X.size(0)
            avg_loss = epoch_loss / len(dataset)
            if epoch % max(1, self.epochs // 5) == 0 or epoch == self.epochs:
                LOGGER.info("Epoch %d/%d - loss: %.4f", epoch, self.epochs, avg_loss)

        self._fitted = True
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """Return predicted probabilities for the positive class."""

        sigmoid_outputs = self._predict_sigmoid(X)
        prob_pos = sigmoid_outputs
        prob_neg = 1.0 - prob_pos
        return np.vstack([prob_neg, prob_pos]).T

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Return hard predictions using 0.5 threshold."""

        return (self._predict_sigmoid(X) >= 0.5).astype(int)

    def save(self, path: Path) -> None:
        """Persist the trained PyTorch model."""

        self._ensure_torch_available()
        if not self._fitted or self.model is None or self.input_dim is None:
            raise RuntimeError("Model must be fitted before saving.")

        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "state_dict": self.model.state_dict(),
            "config": {
                "hidden_dims": self.hidden_dims,
                "dropout": self.dropout,
                "learning_rate": self.learning_rate,
                "batch_size": self.batch_size,
                "epochs": self.epochs,
                "random_state": self.random_state,
                "weight_decay": self.weight_decay,
                "device": self.device,
            },
            "input_dim": self.input_dim,
        }
        torch.save(payload, path)

    @classmethod
    def load(cls, path: Path) -> "NNBaseline":
        """Load a trained PyTorch model from disk."""

        if not TORCH_AVAILABLE:
            raise ImportError("PyTorch is required to load NNBaseline models.")

        checkpoint = torch.load(path, map_location="cpu")
        config = checkpoint["config"]
        model = cls(**config)
        model.input_dim = checkpoint["input_dim"]
        model.model = _MLP(model.input_dim, model.hidden_dims, model.dropout)
        model.model.load_state_dict(checkpoint["state_dict"])
        model.model.to(model.device)
        model._fitted = True
        return model

    def _predict_sigmoid(self, X: np.ndarray) -> np.ndarray:
        self._ensure_torch_available()
        if not self._fitted or self.model is None:
            raise RuntimeError("Model must be fitted before prediction.")

        assert torch is not None
        self.model.eval()
        with torch.no_grad():
            tensors = torch.from_numpy(X.astype(np.float32)).to(self.device)
            logits = self.model(tensors)
            probs = torch.sigmoid(logits).cpu().numpy()
        return probs

    @staticmethod
    def _ensure_torch_available() -> None:
        if not TORCH_AVAILABLE:
            raise ImportError("PyTorch is required for NNBaseline. Please install torch.")
