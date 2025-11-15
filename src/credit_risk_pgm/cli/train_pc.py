"""Train the probabilistic circuit / SPN model."""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

from ..data.paths import get_artifacts_dir
from ..evaluation.metrics import classification_metrics
from ..logging_utils import configure_logging
from ..models.pc_spn import ProbabilisticCircuitSPN
from .common import prepare_application_train

LOGGER = logging.getLogger(__name__)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train SPN probabilistic circuit model.")
    parser.add_argument(
        "--model-path",
        type=Path,
        default=get_artifacts_dir("pc_spn.joblib"),
        help="Where to save the trained model artifact.",
    )
    parser.add_argument("--num-bins", type=int, default=10, help="Number of discretization bins.")
    parser.add_argument(
        "--min-instances-slice",
        type=int,
        default=200,
        help="Minimum instances per slice for learn_parametric.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    configure_logging()
    LOGGER.info("Starting probabilistic circuit training.")

    cfg, splits = prepare_application_train()
    X_train, y_train = splits["train"]
    X_valid, y_valid = splits["valid"]
    X_test, y_test = splits["test"]

    model = ProbabilisticCircuitSPN(
        num_bins=args.num_bins,
        min_instances_slice=args.min_instances_slice,
        random_state=cfg.model.random_state,
    )

    try:
        model.fit(X_train, y_train)
    except ImportError as exc:  # pragma: no cover - triggered when spflow missing
        LOGGER.error("Unable to train probabilistic circuit: %s", exc)
        raise SystemExit(1) from exc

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
    LOGGER.info("Saved probabilistic circuit model to %s", args.model_path)


if __name__ == "__main__":
    main()
