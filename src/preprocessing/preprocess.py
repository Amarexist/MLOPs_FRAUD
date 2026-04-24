from __future__ import annotations

import argparse

import pandas as pd
from sklearn.model_selection import train_test_split

from src.features.feature_engineering import BASE_COLUMNS, TARGET_COLUMN
from src.utils.helpers import get_logger, load_config, parent_directory


LOGGER = get_logger(__name__)


def clean_dataset(frame: pd.DataFrame) -> pd.DataFrame:
    working_frame = frame.copy()
    working_frame = working_frame.drop_duplicates().reset_index(drop=True)
    working_frame["type"] = working_frame["type"].astype(str).str.upper()

    for column in [column for column in BASE_COLUMNS if column != "type"]:
        working_frame[column] = pd.to_numeric(working_frame[column], errors="coerce").fillna(0.0)

    working_frame[TARGET_COLUMN] = pd.to_numeric(working_frame[TARGET_COLUMN], errors="coerce").fillna(0).astype(int)
    return working_frame


def preprocess_data(config_path: str = "config/config.yaml") -> dict[str, Path]:
    config = load_config(config_path)
    data_config = config["data"]
    training_config = config["training"]
    target_column = config["model"]["target"]

    raw_frame = pd.read_csv(data_config["raw_path"])
    cleaned_frame = clean_dataset(raw_frame)

    train_valid_frame, test_frame = train_test_split(
        cleaned_frame,
        test_size=training_config["test_size"],
        random_state=config["project"]["random_state"],
        stratify=cleaned_frame[target_column],
    )

    validation_fraction = training_config["validation_size"] / (1 - training_config["test_size"])
    train_frame, validation_frame = train_test_split(
        train_valid_frame,
        test_size=validation_fraction,
        random_state=config["project"]["random_state"],
        stratify=train_valid_frame[target_column],
    )

    outputs = {
        "train_path": parent_directory(data_config["train_path"]),
        "validation_path": parent_directory(data_config["validation_path"]),
        "test_path": parent_directory(data_config["test_path"]),
    }

    train_frame.to_csv(outputs["train_path"], index=False)
    validation_frame.to_csv(outputs["validation_path"], index=False)
    test_frame.to_csv(outputs["test_path"], index=False)

    LOGGER.info(
        "Saved split datasets with shapes train=%s validation=%s test=%s",
        train_frame.shape,
        validation_frame.shape,
        test_frame.shape,
    )
    return outputs


def main() -> None:
    parser = argparse.ArgumentParser(description="Split the validated dataset into train/validation/test sets.")
    parser.add_argument("--config", default="config/config.yaml")
    args = parser.parse_args()

    preprocess_data(config_path=args.config)


if __name__ == "__main__":
    main()
