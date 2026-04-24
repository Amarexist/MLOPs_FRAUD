from __future__ import annotations

import json
import logging
import os
from pathlib import Path
from typing import Any

import yaml


PROJECT_ROOT = Path(__file__).resolve().parents[2]
LOG_FORMAT = "%(asctime)s | %(levelname)s | %(name)s | %(message)s"


def setup_logging(level: int = logging.INFO) -> None:
    root_logger = logging.getLogger()
    if root_logger.handlers:
        return

    logging.basicConfig(level=level, format=LOG_FORMAT)


def get_logger(name: str) -> logging.Logger:
    setup_logging()
    return logging.getLogger(name)


def project_path(path_like: str | Path) -> Path:
    path = Path(path_like)
    return path if path.is_absolute() else PROJECT_ROOT / path


def ensure_directory(path_like: str | Path) -> Path:
    path = project_path(path_like)
    path.mkdir(parents=True, exist_ok=True)
    return path


def parent_directory(path_like: str | Path) -> Path:
    path = project_path(path_like)
    path.parent.mkdir(parents=True, exist_ok=True)
    return path


def read_yaml(path_like: str | Path) -> dict[str, Any]:
    with project_path(path_like).open("r", encoding="utf-8") as file_pointer:
        return yaml.safe_load(file_pointer) or {}


def write_json(payload: dict[str, Any], path_like: str | Path) -> Path:
    path = parent_directory(path_like)
    with path.open("w", encoding="utf-8") as file_pointer:
        json.dump(payload, file_pointer, indent=2, sort_keys=True)
    return path


def read_json(path_like: str | Path, default: dict[str, Any] | None = None) -> dict[str, Any]:
    path = project_path(path_like)
    if not path.exists():
        return default or {}

    with path.open("r", encoding="utf-8") as file_pointer:
        return json.load(file_pointer)


def load_config(config_path: str = "config/config.yaml") -> dict[str, Any]:
    config = read_yaml(config_path)
    env_mapping = {
        ("kafka", "bootstrap_servers"): "KAFKA_BOOTSTRAP_SERVERS",
        ("mlflow", "tracking_uri"): "MLFLOW_TRACKING_URI",
        ("model", "model_path"): "MODEL_PATH",
        ("model", "threshold_path"): "THRESHOLD_PATH",
        ("model", "live_predictions_path"): "LIVE_PREDICTIONS_PATH",
        ("aws", "region"): "AWS_REGION",
    }

    for (section, key), env_name in env_mapping.items():
        env_value = os.getenv(env_name)
        if env_value:
            config.setdefault(section, {})
            config[section][key] = env_value

    return config


def load_params(params_path: str = "params.yaml") -> dict[str, Any]:
    return read_yaml(params_path)
