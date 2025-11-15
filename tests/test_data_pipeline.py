"""Smoke tests for preprocessing and splits."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np

try:  # pragma: no cover - import guard for optional dependency
    import pandas as pd
except ImportError:  # pragma: no cover
    pd = None

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_PATH = REPO_ROOT / "src"
if str(SRC_PATH) not in sys.path:
    sys.path.insert(0, str(SRC_PATH))

from credit_risk_pgm.config import DataConfig, PROJECT_ROOT  # noqa: E402
from credit_risk_pgm.data.preprocess import preprocess_application_train  # noqa: E402
from credit_risk_pgm.data.splits import train_valid_test_split  # noqa: E402


@unittest.skipIf(pd is None, "pandas is required for this test.")
class DataPipelineSmokeTest(unittest.TestCase):
    """Ensure preprocessing and splitting behave on synthetic data."""

    def setUp(self) -> None:
        rows = 20
        rng = np.random.default_rng(0)
        self.df = pd.DataFrame(
            {
                "SK_ID_CURR": np.arange(rows),
                "TARGET": rng.integers(0, 2, size=rows),
                "AMT_INCOME_TOTAL": rng.normal(loc=200_000, scale=50_000, size=rows),
                "FLAG_OWN_CAR": rng.choice(["Y", "N"], size=rows),
                "NAME_EDUCATION_TYPE": rng.choice(
                    ["Secondary / secondary special", "Higher education"], size=rows
                ),
            }
        )
        self.cfg = DataConfig(
            raw_dir=PROJECT_ROOT / "data" / "raw" / "home_credit_default_risk",
            processed_dir=PROJECT_ROOT / "data" / "processed",
        )

    def test_preprocess_and_split(self) -> None:
        X, y = preprocess_application_train(self.df, self.cfg)
        self.assertEqual(X.shape[0], self.df.shape[0])
        self.assertEqual(len(y), self.df.shape[0])
        self.assertFalse(np.isnan(X.to_numpy()).any())

        splits = train_valid_test_split(
            X,
            y,
            test_size=0.2,
            valid_size=0.1,
            random_state=42,
        )

        total = sum(len(y_part) for _, y_part in splits.values())
        self.assertEqual(total, len(y))
        self.assertTrue(all(part.shape[1] == X.shape[1] for part, _ in splits.values()))


if __name__ == "__main__":  # pragma: no cover
    unittest.main()
