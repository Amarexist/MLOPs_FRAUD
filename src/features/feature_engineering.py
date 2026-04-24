from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from src.utils.helpers import get_logger, load_config, parent_directory, project_path


LOGGER = get_logger(__name__)

BASE_COLUMNS = [
    "step",
    "type",
    "amount",
    "oldbalanceOrg",
    "newbalanceOrig",
    "oldbalanceDest",
    "newbalanceDest",
]
TARGET_COLUMN = "isFraud"
ALLOWED_TRANSACTION_TYPES = {"CASH_IN", "CASH_OUT", "DEBIT", "PAYMENT", "TRANSFER"}
CATEGORICAL_FEATURES = ["type"]
NUMERIC_FEATURES = [
    "step",
    "amount",
    "oldbalanceOrg",
    "newbalanceOrig",
    "oldbalanceDest",
    "newbalanceDest",
    "balance_delta_orig",
    "balance_delta_dest",
    "amount_to_oldbalance_ratio",
    "amount_to_destbalance_ratio",
    "origin_account_drained",
    "destination_balance_growth",
    "cash_like_transaction",
    "hour_of_day",
]
MODEL_FEATURES = CATEGORICAL_FEATURES + NUMERIC_FEATURES


def _validate_columns(frame: pd.DataFrame, include_target: bool = True) -> None:
    required = set(BASE_COLUMNS)
    if include_target:
        required.add(TARGET_COLUMN)

    missing_columns = sorted(required - set(frame.columns))
    if missing_columns:
        raise ValueError(f"Missing required columns: {missing_columns}")


def build_features(frame: pd.DataFrame, include_target: bool = True) -> pd.DataFrame:
    _validate_columns(frame, include_target=include_target)
    working_frame = frame.copy()

    for column in [column for column in BASE_COLUMNS if column != "type"]:
        working_frame[column] = pd.to_numeric(working_frame[column], errors="coerce").fillna(0.0)

    working_frame["type"] = working_frame["type"].astype(str).str.upper()
    working_frame["balance_delta_orig"] = working_frame["oldbalanceOrg"] - working_frame["newbalanceOrig"]
    working_frame["balance_delta_dest"] = working_frame["newbalanceDest"] - working_frame["oldbalanceDest"]
    working_frame["amount_to_oldbalance_ratio"] = working_frame["amount"] / (working_frame["oldbalanceOrg"] + 1.0)
    working_frame["amount_to_destbalance_ratio"] = working_frame["amount"] / (working_frame["oldbalanceDest"] + 1.0)
    working_frame["origin_account_drained"] = (working_frame["newbalanceOrig"] == 0).astype(int)
    working_frame["destination_balance_growth"] = (
        working_frame["newbalanceDest"] > working_frame["oldbalanceDest"]
    ).astype(int)
    working_frame["cash_like_transaction"] = working_frame["type"].isin({"CASH_OUT", "TRANSFER"}).astype(int)
    working_frame["hour_of_day"] = working_frame["step"].astype(int) % 24

    feature_frame = working_frame.loc[:, MODEL_FEATURES].copy()
    if include_target and TARGET_COLUMN in working_frame.columns:
        feature_frame[TARGET_COLUMN] = pd.to_numeric(working_frame[TARGET_COLUMN], errors="coerce").fillna(0).astype(int)

    return feature_frame


def materialize_feature_sets(config_path: str = "config/config.yaml") -> dict[str, Path]:
    config = load_config(config_path)
    data_config = config["data"]

    split_mapping = {
        "train_path": "train_features_path",
        "validation_path": "validation_features_path",
        "test_path": "test_features_path",
    }

    generated_paths: dict[str, Path] = {}
    reference_frame = None

    for split_key, feature_key in split_mapping.items():
        source_path = project_path(data_config[split_key])
        target_path = parent_directory(data_config[feature_key])
        split_frame = pd.read_csv(source_path)
        feature_frame = build_features(split_frame, include_target=True)
        feature_frame.to_csv(target_path, index=False)
        generated_paths[feature_key] = target_path

        if split_key == "train_path":
            reference_frame = feature_frame.drop(columns=[TARGET_COLUMN])

    if reference_frame is not None:
        reference_path = parent_directory(data_config["reference_path"])
        reference_frame.to_csv(reference_path, index=False)
        generated_paths["reference_path"] = reference_path

    LOGGER.info("Generated feature files: %s", generated_paths)
    return generated_paths


def main() -> None:
    parser = argparse.ArgumentParser(description="Create feature datasets for training and monitoring.")
    parser.add_argument("--config", default="config/config.yaml")
    args = parser.parse_args()

    materialize_feature_sets(config_path=args.config)


if __name__ == "__main__":
    main()
