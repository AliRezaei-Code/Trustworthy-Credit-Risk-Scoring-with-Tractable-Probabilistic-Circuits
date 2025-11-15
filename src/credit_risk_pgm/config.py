"""Configuration dataclasses for the credit risk project."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

__all__ = [
    "PROJECT_ROOT",
    "DataConfig",
    "ModelConfig",
    "ProjectConfig",
    "get_default_config",
]

PROJECT_ROOT = Path(__file__).resolve().parents[2]


@dataclass(frozen=True)
class DataConfig:
    """Configuration for dataset locations and schema."""

    raw_dir: Path
    processed_dir: Path
    target_column: str = "TARGET"
    id_column: str = "SK_ID_CURR"


@dataclass(frozen=True)
class ModelConfig:
    """Configuration shared across model training routines."""

    random_state: int = 42
    test_size: float = 0.2
    validation_size: float = 0.1


@dataclass(frozen=True)
class ProjectConfig:
    """Bundle of common configuration sections."""

    data: DataConfig
    model: ModelConfig


def get_default_config() -> ProjectConfig:
    """Return the default project configuration."""

    data_cfg = DataConfig(
        raw_dir=PROJECT_ROOT / "data" / "raw" / "home_credit_default_risk",
        processed_dir=PROJECT_ROOT / "data" / "processed",
    )
    model_cfg = ModelConfig()
    return ProjectConfig(data=data_cfg, model=model_cfg)
