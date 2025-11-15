"""Utilities for constructing project-relative paths."""

from __future__ import annotations

from pathlib import Path

__all__ = [
    "get_project_root",
    "get_raw_data_dir",
    "get_processed_data_dir",
    "get_artifacts_dir",
    "get_reports_dir",
]


def get_project_root() -> Path:
    """Return the root directory of the repository."""

    return Path(__file__).resolve().parents[3]


def get_raw_data_dir() -> Path:
    """Return the path to the raw Home Credit dataset directory."""

    return get_project_root() / "data" / "raw" / "home_credit_default_risk"


def get_processed_data_dir() -> Path:
    """Return the path to the processed data directory."""

    return get_project_root() / "data" / "processed"


def get_artifacts_dir(subdir: str | None = None) -> Path:
    """Return the path to the artifacts directory, optionally with subfolder."""

    base = get_project_root() / "models"
    return base / subdir if subdir else base


def get_reports_dir() -> Path:
    """Return the path to the reports directory."""

    return get_project_root() / "reports"
