from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from typing import Any

import joblib
import pandas as pd

from src.features.feature_engineering import BASE_COLUMNS, MODEL_FEATURES, build_features
from src.utils.helpers import get_logger, load_config, read_json


LOGGER = get_logger(__name__)


@dataclass
class FraudPredictor:
    config_path: str = "config/config.yaml"
    model_path: str | None = None
    threshold_path: str | None = None
    raise_on_missing_model: bool = True

    def __post_init__(self) -> None:
        self.config = load_config(self.config_path)
        model_config = self.config["model"]
        self.model_path = self.model_path or model_config["model_path"]
        self.threshold_path = self.threshold_path or model_config["threshold_path"]
        self.model = None
        self.threshold = float(read_json(self.threshold_path).get("threshold", 0.5))

        try:
            self.model = joblib.load(self.model_path)
        except FileNotFoundError:
            if self.raise_on_missing_model:
                raise
            LOGGER.warning("Model not available at %s", self.model_path)

    def is_ready(self) -> bool:
        return self.model is not None

    def predict_dataframe(self, frame: pd.DataFrame) -> pd.DataFrame:
        if self.model is None:
            raise RuntimeError("Model artifact is not available. Train the model first.")

        feature_frame = build_features(frame, include_target=False)
        probabilities = self.model.predict_proba(feature_frame[MODEL_FEATURES])[:, 1]
        predictions = (probabilities >= self.threshold).astype(int)

        result_frame = frame.copy()
        result_frame["fraud_probability"] = probabilities
        result_frame["fraud_prediction"] = predictions
        return result_frame

    def predict_record(self, record: dict[str, Any]) -> dict[str, Any]:
        frame = pd.DataFrame([record], columns=BASE_COLUMNS)
        prediction_frame = self.predict_dataframe(frame)
        return prediction_frame.iloc[0].to_dict()


def main() -> None:
    parser = argparse.ArgumentParser(description="Predict fraud risk for a single transaction JSON payload.")
    parser.add_argument("--config", default="config/config.yaml")
    parser.add_argument("--json", required=True, help="Transaction payload as a JSON string")
    args = parser.parse_args()

    predictor = FraudPredictor(config_path=args.config)
    payload = json.loads(args.json)
    result = predictor.predict_record(payload)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
