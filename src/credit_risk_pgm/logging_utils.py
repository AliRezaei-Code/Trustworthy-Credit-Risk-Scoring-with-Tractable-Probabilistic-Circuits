"""Logging helpers for CLI entry points."""

from __future__ import annotations

import logging

LOGGER_FORMAT = "%(asctime)s - %(name)s - %(levelname)s - %(message)s"


def configure_logging(level: int = logging.INFO) -> None:
    """Configure root logging with a timestamped format."""

    root_logger = logging.getLogger()
    if root_logger.handlers:
        root_logger.setLevel(level)
        return

    logging.basicConfig(level=level, format=LOGGER_FORMAT, datefmt="%Y-%m-%d %H:%M:%S")
