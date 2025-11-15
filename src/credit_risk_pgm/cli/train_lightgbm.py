"""Train the LightGBM baseline model."""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

from ..data.paths import get_artifacts_dir
from ..evaluation.metrics import classification_metrics
from ..logging_utils import configure_logging
from ..models.lightgbm_baseline import LightGBMBaseline
from .common import prepare_application_train

LOGGER = logging.getLogger(__name__)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train LightGBM baseline for credit risk.")
    parser.add_argument(
        "--model-path",
        type=Path,
        default=get_artifacts_dir("lightgbm_baseline.joblib"),
        help="Where to save the trained model artifact.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    configure_logging()
    LOGGER.info("Starting LightGBM training.")

    cfg, splits = prepare_application_train()
    X_train, y_train = splits["train"]
    X_valid, y_valid = splits["valid"]
    X_test, y_test = splits["test"]

    model = LightGBMBaseline(random_state=cfg.model.random_state)
    model.fit(X_train, y_train)

    val_metrics = classification_metrics(y_valid, model.predict_proba(X_valid), thresholds=[0.5])
    LOGGER.info(
        "Validation metrics - ROC AUC: %.4f | PR AUC: %.4f",
        val_metrics["roc_auc"],
        val_metrics["pr_auc"],
    )

    test_metrics = classification_metrics(y_test, model.predict_proba(X_test), thresholds=[0.5])
    LOGGER.info(
        "Test metrics - ROC AUC: %.4f | PR AUC: %.4f",
        test_metrics["roc_auc"],
        test_metrics["pr_auc"],
    )

    args.model_path.parent.mkdir(parents=True, exist_ok=True)
    model.save(args.model_path)
    LOGGER.info("Saved LightGBM model to %s", args.model_path)


if __name__ == "__main__":
    main()
