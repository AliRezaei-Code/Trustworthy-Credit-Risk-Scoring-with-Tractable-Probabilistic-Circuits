"""OOD evaluation stubs."""

from __future__ import annotations

import numpy as np

from ..models.pc_spn import ProbabilisticCircuitSPN


def log_likelihood_scores_pc(pc_model: ProbabilisticCircuitSPN, X: np.ndarray) -> np.ndarray:
    """TODO: compute per-sample log likelihoods from the probabilistic circuit."""

    raise NotImplementedError("TODO: implement log-likelihood scoring for SPN model.")


def evaluate_ood_separation(in_scores: np.ndarray, out_scores: np.ndarray) -> dict[str, float]:
    """TODO: evaluate separation metrics between in- and out-of-distribution samples."""

    raise NotImplementedError("TODO: implement OOD separation metrics.")
