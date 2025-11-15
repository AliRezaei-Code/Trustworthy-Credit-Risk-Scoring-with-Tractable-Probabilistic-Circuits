"""Train the neural network baseline model."""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

from ..data.paths import get_artifacts_dir
from ..evaluation.metrics import classification_metrics
from ..logging_utils import configure_logging
from ..models.nn_baseline import NNBaseline
from .common import prepare_application_train

LOGGER = logging.getLogger(__name__)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train neural network baseline.")
    parser.add_argument(
        "--model-path",
        type=Path,
        default=get_artifacts_dir("nn_baseline.pt"),
        help="Where to save the trained model artifact.",
    )
    parser.add_argument("--epochs", type=int, default=20, help="Training epochs.")
    parser.add_argument("--batch-size", type=int, default=256, help="Mini-batch size.")
    parser.add_argument(
        "--learning-rate",
        type=float,
        default=1e-3,
        help="Adam optimizer learning rate.",
    )
    parser.add_argument("--dropout", type=float, default=0.2, help="Dropout probability.")
    parser.add_argument("--device", type=str, default="cpu", help="Torch device identifier.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    configure_logging()
    LOGGER.info("Starting neural network training.")

    cfg, splits = prepare_application_train()
    X_train, y_train = splits["train"]
    X_valid, y_valid = splits["valid"]
    X_test, y_test = splits["test"]

    model = NNBaseline(
        epochs=args.epochs,
        batch_size=args.batch_size,
        learning_rate=args.learning_rate,
        dropout=args.dropout,
        random_state=cfg.model.random_state,
        device=args.device,
    )

    try:
        model.fit(X_train, y_train)
    except ImportError as exc:  # pragma: no cover - triggered when torch missing
        LOGGER.error("Unable to train neural network: %s", exc)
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
    LOGGER.info("Saved neural network model to %s", args.model_path)


if __name__ == "__main__":
    main()
