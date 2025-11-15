"""Evaluate all trained models on the held-out test set."""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

import numpy as np

from ..data.paths import get_artifacts_dir, get_reports_dir
from ..evaluation.calibration import calibration_curve_data, expected_calibration_error
from ..evaluation.metrics import classification_metrics
from ..evaluation.ood import evaluate_ood_separation, log_likelihood_scores_pc
from ..logging_utils import configure_logging
from ..models.lightgbm_baseline import LightGBMBaseline
from ..models.nn_baseline import NNBaseline
from ..models.pc_spn import ProbabilisticCircuitSPN
from .common import prepare_application_train

LOGGER = logging.getLogger(__name__)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate trained credit risk models.")
    parser.add_argument(
        "--report-path",
        type=Path,
        default=get_reports_dir() / "metrics_summary.json",
        help="Where to write the evaluation summary JSON.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    configure_logging()

    cfg, splits = prepare_application_train()
    X_test, y_test = splits["test"]

    model_specs = {
        "lightgbm": {
            "path": get_artifacts_dir("lightgbm_baseline.joblib"),
            "loader": LightGBMBaseline.load,
        },
        "nn": {"path": get_artifacts_dir("nn_baseline.pt"), "loader": NNBaseline.load},
        "pc_spn": {"path": get_artifacts_dir("pc_spn.joblib"), "loader": ProbabilisticCircuitSPN.load},
    }

    results: dict[str, dict[str, object]] = {}
    for name, spec in model_specs.items():
        model_path: Path = spec["path"]
        loader = spec["loader"]

        if not model_path.exists():
            LOGGER.warning("Skipping %s evaluation: model artifact not found at %s", name, model_path)
            continue

        LOGGER.info("Evaluating %s model from %s", name, model_path)

        try:
            model = loader(model_path)
        except ImportError as exc:  # pragma: no cover - triggered when deps missing
            LOGGER.warning("Unable to load %s: %s", name, exc)
            continue

        y_prob = model.predict_proba(X_test)
        metrics = classification_metrics(y_test, y_prob, thresholds=[0.5])
        mean_pred, frac_pos, counts = calibration_curve_data(y_test, y_prob)
        ece = expected_calibration_error(y_test, y_prob)

        results[name] = {
            "roc_auc": float(metrics["roc_auc"]),
            "pr_auc": float(metrics["pr_auc"]),
            "ece": float(ece),
            "threshold_metrics": metrics.get("threshold_metrics", []),
            "calibration": {
                "mean_pred": mean_pred.tolist(),
                "frac_pos": frac_pos.tolist(),
                "counts": counts.tolist(),
            },
        }

        if isinstance(model, ProbabilisticCircuitSPN):
            try:
                in_scores = log_likelihood_scores_pc(model, X_test)
                rng = np.random.default_rng(cfg.model.random_state)
                shuffled = X_test.copy()
                for col in range(shuffled.shape[1]):
                    rng.shuffle(shuffled[:, col])
                out_scores = log_likelihood_scores_pc(model, shuffled)
                ood_metrics = evaluate_ood_separation(in_scores, out_scores)
                results[name]["ood"] = {k: float(v) for k, v in ood_metrics.items()}
            except Exception as exc:  # pragma: no cover - defensive
                LOGGER.warning("Failed to compute OOD metrics for %s: %s", name, exc)

    if not results:
        LOGGER.warning("No models were evaluated.")

    args.report_path.parent.mkdir(parents=True, exist_ok=True)
    with args.report_path.open("w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    LOGGER.info("Wrote evaluation summary to %s", args.report_path)


if __name__ == "__main__":
    main()
