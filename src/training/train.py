from __future__ import annotations

import argparse
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import average_precision_score, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.features.feature_engineering import CATEGORICAL_FEATURES, MODEL_FEATURES, NUMERIC_FEATURES, TARGET_COLUMN
from src.utils.helpers import get_logger, load_config, load_params, parent_directory, write_json


LOGGER = get_logger(__name__)


def build_model_pipeline(model_params: dict[str, Any], random_state: int) -> Pipeline:
    preprocessor = ColumnTransformer(
        transformers=[
            (
                "numeric",
                Pipeline(
                    steps=[
                        ("imputer", SimpleImputer(strategy="median")),
                        ("scaler", StandardScaler()),
                    ]
                ),
                NUMERIC_FEATURES,
            ),
            (
                "categorical",
                Pipeline(
                    steps=[
                        ("imputer", SimpleImputer(strategy="most_frequent")),
                        ("encoder", OneHotEncoder(handle_unknown="ignore")),
                    ]
                ),
                CATEGORICAL_FEATURES,
            ),
        ],
        remainder="drop",
    )

    classifier = RandomForestClassifier(
        n_estimators=model_params["n_estimators"],
        max_depth=model_params["max_depth"],
        min_samples_leaf=model_params["min_samples_leaf"],
        min_samples_split=model_params["min_samples_split"],
        class_weight=model_params["class_weight"],
        random_state=random_state,
        n_jobs=-1,
    )

    return Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("classifier", classifier),
        ]
    )


def compute_metrics(y_true: pd.Series, probabilities: np.ndarray, threshold: float) -> dict[str, float]:
    predictions = (probabilities >= threshold).astype(int)
    return {
        "roc_auc": float(roc_auc_score(y_true, probabilities)),
        "average_precision": float(average_precision_score(y_true, probabilities)),
        "precision": float(precision_score(y_true, predictions, zero_division=0)),
        "recall": float(recall_score(y_true, predictions, zero_division=0)),
        "f1": float(f1_score(y_true, predictions, zero_division=0)),
        "threshold": float(threshold),
    }


def select_threshold(y_true: pd.Series, probabilities: np.ndarray, evaluation_params: dict[str, float]) -> dict[str, float]:
    threshold_values = np.arange(
        evaluation_params["threshold_grid_start"],
        evaluation_params["threshold_grid_stop"] + 1e-9,
        evaluation_params["threshold_grid_step"],
    )

    best_result = {"threshold": 0.5, "score": -1.0}
    for threshold in threshold_values:
        score = f1_score(y_true, (probabilities >= threshold).astype(int), zero_division=0)
        if score > best_result["score"]:
            best_result = {"threshold": float(threshold), "score": float(score)}

    return best_result


def maybe_log_mlflow(config: dict[str, Any], model: Pipeline, metrics: dict[str, Any], params: dict[str, Any]) -> None:
    try:
        import mlflow

        mlflow.set_tracking_uri(config["mlflow"]["tracking_uri"])
        mlflow.set_experiment(config["mlflow"]["experiment_name"])

        with mlflow.start_run(run_name="fraud-training"):
            mlflow.log_params(params)
            flat_metrics = {
                f"{split}_{metric_name}": metric_value
                for split, split_metrics in metrics.items()
                for metric_name, metric_value in split_metrics.items()
            }
            mlflow.log_metrics(flat_metrics)
            mlflow.sklearn.log_model(model, artifact_path="fraud_model")
    except Exception as exc:  # pragma: no cover - optional integration
        LOGGER.warning("Skipping MLflow logging: %s", exc)


def train_model(config_path: str = "config/config.yaml", params_path: str = "params.yaml") -> dict[str, Any]:
    config = load_config(config_path)
    params = load_params(params_path)
    data_config = config["data"]
    model_config = config["model"]

    train_frame = pd.read_csv(data_config["train_features_path"])
    validation_frame = pd.read_csv(data_config["validation_features_path"])
    test_frame = pd.read_csv(data_config["test_features_path"])

    X_train = train_frame[MODEL_FEATURES]
    y_train = train_frame[TARGET_COLUMN]
    X_validation = validation_frame[MODEL_FEATURES]
    y_validation = validation_frame[TARGET_COLUMN]
    X_test = test_frame[MODEL_FEATURES]
    y_test = test_frame[TARGET_COLUMN]

    model = build_model_pipeline(params["model"], random_state=config["project"]["random_state"])
    model.fit(X_train, y_train)

    validation_probabilities = model.predict_proba(X_validation)[:, 1]
    threshold_result = select_threshold(y_validation, validation_probabilities, params["evaluation"])
    chosen_threshold = threshold_result["threshold"]

    metrics = {
        "validation": compute_metrics(y_validation, validation_probabilities, chosen_threshold),
        "test": compute_metrics(y_test, model.predict_proba(X_test)[:, 1], chosen_threshold),
    }

    model_path = parent_directory(model_config["model_path"])
    threshold_path = parent_directory(model_config["threshold_path"])
    metrics_path = parent_directory(model_config["metrics_path"])

    joblib.dump(model, model_path)
    write_json({"threshold": chosen_threshold}, threshold_path)
    write_json(metrics, metrics_path)
    maybe_log_mlflow(config, model, metrics, params["model"])

    LOGGER.info("Saved model to %s", model_path)
    return {"model_path": str(model_path), "threshold": chosen_threshold, "metrics": metrics}


def main() -> None:
    parser = argparse.ArgumentParser(description="Train the fraud detection classifier.")
    parser.add_argument("--config", default="config/config.yaml")
    parser.add_argument("--params", default="params.yaml")
    args = parser.parse_args()

    train_model(config_path=args.config, params_path=args.params)


if __name__ == "__main__":
    main()
