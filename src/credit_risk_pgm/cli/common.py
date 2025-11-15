"""Shared helper utilities for CLI scripts."""

from __future__ import annotations

from typing import Tuple

import numpy as np

from ..config import ProjectConfig, get_default_config
from ..data.load_raw import load_home_credit_raw
from ..data.preprocess import preprocess_application_train
from ..data.splits import train_valid_test_split

__all__ = ["prepare_application_train"]


def prepare_application_train(
    cfg: ProjectConfig | None = None,
) -> tuple[ProjectConfig, dict[str, tuple[np.ndarray, np.ndarray]]]:
    """Load, preprocess, and split the application_train table."""

    cfg = cfg or get_default_config()
    datasets = load_home_credit_raw(cfg.data.raw_dir)
    application_train = datasets["application_train"]
    X, y = preprocess_application_train(application_train, cfg.data)
    splits = train_valid_test_split(
        X,
        y,
        test_size=cfg.model.test_size,
        valid_size=cfg.model.validation_size,
        random_state=cfg.model.random_state,
    )
    return cfg, splits
