from __future__ import annotations

from copy import deepcopy
from pathlib import Path

import pandas as pd
import pytest
import yaml

from src.features.feature_engineering import materialize_feature_sets
from src.preprocessing.preprocess import preprocess_data
from src.training.train import train_model
from src.utils.helpers import PROJECT_ROOT, load_config
from src.validation.validate import validate_dataset


def build_synthetic_transactions(num_rows: int = 80) -> pd.DataFrame:
    transaction_types = ["PAYMENT", "CASH_IN", "DEBIT", "CASH_OUT", "TRANSFER"]
    rows = []

    for index in range(num_rows):
        is_fraud = 1 if index % 6 == 0 else 0
        transaction_type = "TRANSFER" if is_fraud else transaction_types[index % len(transaction_types)]
        amount = 180000.0 + (index * 500.0) if is_fraud else 1500.0 + (index * 85.0)
        old_balance_org = 200000.0 + (index * 1000.0) if is_fraud else 60000.0 + (index * 750.0)
        new_balance_org = max(old_balance_org - amount, 0.0)
        old_balance_dest = 1000.0 + (index * 40.0) if is_fraud else 35000.0 + (index * 400.0)
        new_balance_dest = old_balance_dest + amount

        rows.append(
            {
                "step": index + 1,
                "type": transaction_type,
                "amount": round(amount, 2),
                "oldbalanceOrg": round(old_balance_org, 2),
                "newbalanceOrig": round(new_balance_org, 2),
                "oldbalanceDest": round(old_balance_dest, 2),
                "newbalanceDest": round(new_balance_dest, 2),
                "isFraud": is_fraud,
            }
        )

    return pd.DataFrame(rows)


@pytest.fixture
def temp_project(tmp_path: Path) -> dict[str, str]:
    base_config = deepcopy(load_config())
    workspace = tmp_path / "workspace"
    workspace.mkdir(parents=True, exist_ok=True)

    raw_path = workspace / "raw.csv"
    validation_report = workspace / "validation_report.json"
    train_path = workspace / "train.csv"
    validation_path = workspace / "validation.csv"
    test_path = workspace / "test.csv"
    train_features_path = workspace / "train_features.csv"
    validation_features_path = workspace / "validation_features.csv"
    test_features_path = workspace / "test_features.csv"
    reference_path = workspace / "reference_features.csv"
    model_path = workspace / "model.joblib"
    threshold_path = workspace / "threshold.json"
    metrics_path = workspace / "metrics.json"
    live_predictions_path = workspace / "live_predictions.jsonl"
    drift_report_path = workspace / "drift_report.json"

    dataset = build_synthetic_transactions()
    dataset.to_csv(raw_path, index=False)

    base_config["data"]["raw_path"] = str(raw_path)
    base_config["data"]["validation_report"] = str(validation_report)
    base_config["data"]["train_path"] = str(train_path)
    base_config["data"]["validation_path"] = str(validation_path)
    base_config["data"]["test_path"] = str(test_path)
    base_config["data"]["train_features_path"] = str(train_features_path)
    base_config["data"]["validation_features_path"] = str(validation_features_path)
    base_config["data"]["test_features_path"] = str(test_features_path)
    base_config["data"]["reference_path"] = str(reference_path)
    base_config["model"]["model_path"] = str(model_path)
    base_config["model"]["threshold_path"] = str(threshold_path)
    base_config["model"]["metrics_path"] = str(metrics_path)
    base_config["model"]["live_predictions_path"] = str(live_predictions_path)
    base_config["monitoring"]["drift_report_path"] = str(drift_report_path)

    config_path = workspace / "config.yaml"
    with config_path.open("w", encoding="utf-8") as file_pointer:
        yaml.safe_dump(base_config, file_pointer)

    return {
        "config_path": str(config_path),
        "params_path": str(PROJECT_ROOT / "params.yaml"),
        "workspace": str(workspace),
    }


@pytest.fixture
def trained_project(temp_project: dict[str, str]) -> dict[str, str]:
    validate_dataset(temp_project["config_path"])
    preprocess_data(temp_project["config_path"])
    materialize_feature_sets(temp_project["config_path"])
    train_model(temp_project["config_path"], temp_project["params_path"])
    return temp_project
