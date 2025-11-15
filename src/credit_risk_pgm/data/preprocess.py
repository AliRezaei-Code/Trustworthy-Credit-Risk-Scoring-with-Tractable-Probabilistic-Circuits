"""Preprocessing utilities for tabular features."""

from __future__ import annotations

import logging
from typing import Tuple

import pandas as pd

from ..config import DataConfig

LOGGER = logging.getLogger(__name__)


def preprocess_application_train(
    df: pd.DataFrame, cfg: DataConfig
) -> Tuple[pd.DataFrame, pd.Series]:
    """Preprocess the application_train table."""

    if cfg.target_column not in df.columns:
        raise KeyError(f"Target column '{cfg.target_column}' not found in dataframe.")

    data = df.copy()
    y = data[cfg.target_column].astype(int)
    feature_cols = data.columns.drop(cfg.target_column)
    X = data[feature_cols].copy()

    if cfg.id_column in X.columns:
        X = X.drop(columns=[cfg.id_column])

    numeric_cols = X.select_dtypes(include=["number"]).columns.tolist()
    categorical_cols = [col for col in X.columns if col not in numeric_cols]

    LOGGER.info(
        "Preprocessing features: %d numeric, %d categorical", len(numeric_cols), len(categorical_cols)
    )

    if numeric_cols:
        medians = X[numeric_cols].median()
        X[numeric_cols] = X[numeric_cols].fillna(medians)
        LOGGER.debug("Filled numeric NaNs with medians.")

    for col in categorical_cols:
        series = X[col]
        mode = series.mode(dropna=True)
        fill_value = mode.iloc[0] if not mode.empty else "Unknown"
        X[col] = series.fillna(fill_value).astype(str)

    X_processed = pd.get_dummies(X, dummy_na=False)
    LOGGER.info("Finished preprocessing. Feature dimension: %d", X_processed.shape[1])

    return X_processed, y
