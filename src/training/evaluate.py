from __future__ import annotations

import argparse
from typing import Any

import joblib
import pandas as pd

from src.features.feature_engineering import MODEL_FEATURES, TARGET_COLUMN
from src.training.train import compute_metrics
from src.utils.helpers import get_logger, load_config, read_json, write_json


LOGGER = get_logger(__name__)


def evaluate_model_artifacts(config_path: str = "config/config.yaml") -> dict[str, Any]:
    config = load_config(config_path)
    data_config = config["data"]
    model_config = config["model"]

    evaluation_frame = pd.read_csv(data_config["test_features_path"])
    model = joblib.load(model_config["model_path"])
    threshold = read_json(model_config["threshold_path"]).get("threshold", 0.5)

    X_test = evaluation_frame[MODEL_FEATURES]
    y_test = evaluation_frame[TARGET_COLUMN]
    probabilities = model.predict_proba(X_test)[:, 1]

    evaluation_metrics = {"test": compute_metrics(y_test, probabilities, float(threshold))}
    write_json(evaluation_metrics, model_config["metrics_path"])

    LOGGER.info("Evaluation complete with threshold=%s", threshold)
    return evaluation_metrics


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate the saved fraud detection model.")
    parser.add_argument("--config", default="config/config.yaml")
    args = parser.parse_args()

    evaluate_model_artifacts(config_path=args.config)


if __name__ == "__main__":
    main()
