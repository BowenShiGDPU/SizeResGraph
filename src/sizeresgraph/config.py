from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml


class ConfigError(ValueError):
    pass


def load_config(path: str | Path) -> dict[str, Any]:
    config_path = Path(path)
    if not config_path.exists():
        raise ConfigError(f"Configuration file does not exist: {config_path}")
    with config_path.open("r", encoding="utf-8") as handle:
        config = yaml.safe_load(handle)
    if not isinstance(config, dict):
        raise ConfigError("Configuration root must be a mapping")
    _validate_config(config)
    return config


def _validate_config(config: dict[str, Any]) -> None:
    for section in ["project", "paths", "logging", "data", "model", "training"]:
        if section not in config:
            raise ConfigError(f"Missing configuration section: {section}")
    if "random_seed" not in config["project"]:
        raise ConfigError("Missing project.random_seed")
    if "graph_arrays" not in config["paths"]:
        raise ConfigError("Missing paths.graph_arrays")
    if "output_dir" not in config["paths"]:
        raise ConfigError("Missing paths.output_dir")


def resolve_path(config_path: str | Path, value: str | Path) -> Path:
    path = Path(value).expanduser()
    if path.is_absolute():
        return path
    return Path(config_path).resolve().parent / path

