"""Data splitting helpers."""

from __future__ import annotations

from typing import Any

import numpy as np
from sklearn.model_selection import train_test_split


def train_valid_test_split(
    X: Any,
    y: Any,
    test_size: float,
    valid_size: float,
    random_state: int,
) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """Split arrays into train/validation/test blocks."""

    X_array = _ensure_array(X)
    y_array = _ensure_array(y).ravel()

    X_train_full, X_test, y_train_full, y_test = train_test_split(
        X_array,
        y_array,
        test_size=test_size,
        stratify=y_array,
        random_state=random_state,
    )

    valid_fraction = valid_size / (1.0 - test_size)
    X_train, X_valid, y_train, y_valid = train_test_split(
        X_train_full,
        y_train_full,
        test_size=valid_fraction,
        stratify=y_train_full,
        random_state=random_state,
    )

    return {
        "train": (X_train, y_train),
        "valid": (X_valid, y_valid),
        "test": (X_test, y_test),
    }


def _ensure_array(data: Any) -> np.ndarray:
    """Convert pandas objects to numpy arrays."""

    if hasattr(data, "to_numpy"):
        return data.to_numpy()
    return np.asarray(data)
