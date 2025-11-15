"""Raw data loading helpers for the Home Credit dataset."""

from __future__ import annotations

import logging
from pathlib import Path

import pandas as pd

LOGGER = logging.getLogger(__name__)

MANDATORY_FILES = ("application_train",)
OPTIONAL_FILES = ("application_test", "bureau")


def load_home_credit_raw(raw_dir: Path) -> dict[str, pd.DataFrame]:
    """Load available CSVs from the raw data directory."""

    datasets: dict[str, pd.DataFrame] = {}
    for stem in (*MANDATORY_FILES, *OPTIONAL_FILES):
        csv_path = raw_dir / f"{stem}.csv"
        if not csv_path.exists():
            level = logging.ERROR if stem in MANDATORY_FILES else logging.WARNING
            LOGGER.log(level, "Missing expected file: %s", csv_path)
            if stem in MANDATORY_FILES:
                raise FileNotFoundError(f"Required file not found: {csv_path}")
            continue

        df = pd.read_csv(csv_path)
        LOGGER.info("Loaded %s with shape %s", stem, df.shape)
        datasets[stem] = df

    return datasets
