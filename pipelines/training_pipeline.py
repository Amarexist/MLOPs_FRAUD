from __future__ import annotations

import argparse
from typing import Any, Callable

from monitoring.drift_detection import detect_drift
from src.features.feature_engineering import materialize_feature_sets
from src.ingestion.ingest import ingest_data
from src.preprocessing.preprocess import preprocess_data
from src.training.evaluate import evaluate_model_artifacts
from src.training.train import train_model
from src.validation.validate import validate_dataset


def _identity_decorator(function: Callable[..., Any] | None = None, **_: Any) -> Callable[..., Any]:
    def decorator(inner_function: Callable[..., Any]) -> Callable[..., Any]:
        return inner_function

    if function is not None:
        return function
    return decorator


try:  # pragma: no cover - optional integration
    from prefect import flow, task
except Exception:  # pragma: no cover - optional integration
    flow = task = _identity_decorator


@task
def run_ingestion(config_path: str, force: bool = False) -> str:
    return str(ingest_data(config_path=config_path, force=force))


@task
def run_validation(config_path: str) -> dict[str, Any]:
    return validate_dataset(config_path=config_path)


@task
def run_preprocessing(config_path: str) -> dict[str, str]:
    return {key: str(path) for key, path in preprocess_data(config_path=config_path).items()}


@task
def run_feature_engineering(config_path: str) -> dict[str, str]:
    return {key: str(path) for key, path in materialize_feature_sets(config_path=config_path).items()}


@task
def run_training(config_path: str, params_path: str) -> dict[str, Any]:
    return train_model(config_path=config_path, params_path=params_path)


@task
def run_evaluation(config_path: str) -> dict[str, Any]:
    return evaluate_model_artifacts(config_path=config_path)


@flow(name="fraud-training-pipeline")
def run_training_pipeline(
    config_path: str = "config/config.yaml",
    params_path: str = "params.yaml",
    force_ingest: bool = False,
) -> dict[str, Any]:
    run_ingestion(config_path=config_path, force=force_ingest)
    validation_report = run_validation(config_path=config_path)
    run_preprocessing(config_path=config_path)
    run_feature_engineering(config_path=config_path)
    training_report = run_training(config_path=config_path, params_path=params_path)
    evaluation_report = run_evaluation(config_path=config_path)

    return {
        "validation": validation_report,
        "training": training_report,
        "evaluation": evaluation_report,
    }


def retrain_if_needed(config_path: str = "config/config.yaml", params_path: str = "params.yaml") -> dict[str, Any]:
    drift_report = detect_drift(config_path=config_path)
    if not drift_report.get("should_retrain", False):
        return {"retrained": False, "drift_report": drift_report}

    pipeline_report = run_training_pipeline(config_path=config_path, params_path=params_path, force_ingest=False)
    return {"retrained": True, "drift_report": drift_report, "pipeline_report": pipeline_report}


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the fraud detection training pipeline.")
    parser.add_argument("--config", default="config/config.yaml")
    parser.add_argument("--params", default="params.yaml")
    parser.add_argument("--force-ingest", action="store_true")
    parser.add_argument("--retrain-if-needed", action="store_true")
    args = parser.parse_args()

    if args.retrain_if_needed:
        retrain_if_needed(config_path=args.config, params_path=args.params)
    else:
        run_training_pipeline(config_path=args.config, params_path=args.params, force_ingest=args.force_ingest)


if __name__ == "__main__":
    main()
