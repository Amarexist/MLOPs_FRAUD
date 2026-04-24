from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from src.features.feature_engineering import ALLOWED_TRANSACTION_TYPES, BASE_COLUMNS, TARGET_COLUMN
from src.utils.helpers import get_logger, load_config, parent_directory, write_json


LOGGER = get_logger(__name__)


def run_optional_great_expectations(frame: pd.DataFrame) -> dict[str, object]:
    try:
        import great_expectations as gx

        context = gx.get_context(mode="ephemeral")
        data_source = context.data_sources.add_pandas("fraud_data_source")
        data_asset = data_source.add_dataframe_asset(name="fraud_transactions")
        batch_definition = data_asset.add_batch_definition_whole_dataframe("full_dataset")
        batch = batch_definition.get_batch(batch_parameters={"dataframe": frame})

        checks = {
            "amount_not_null": batch.expect_column_values_to_not_be_null("amount").success,
            "transaction_type_known": batch.expect_column_values_to_be_in_set(
                "type", sorted(ALLOWED_TRANSACTION_TYPES)
            ).success,
            "fraud_label_binary": batch.expect_column_values_to_be_in_set("isFraud", [0, 1]).success,
        }

        return {"available": True, "checks": checks}
    except Exception as exc:  # pragma: no cover - integration fallback
        return {"available": False, "error": str(exc)}


def validate_dataset(config_path: str = "config/config.yaml") -> dict[str, object]:
    config = load_config(config_path)
    data_config = config["data"]
    raw_path = Path(parent_directory(data_config["raw_path"]))
    frame = pd.read_csv(raw_path)

    required_columns = set(BASE_COLUMNS + [TARGET_COLUMN])
    missing_columns = sorted(required_columns - set(frame.columns))

    numeric_columns = [column for column in BASE_COLUMNS if column != "type"]
    negative_value_columns = {
        column: int((pd.to_numeric(frame[column], errors="coerce") < 0).sum())
        for column in numeric_columns
    }

    report = {
        "passed": not missing_columns,
        "row_count": int(len(frame)),
        "column_count": int(frame.shape[1]),
        "missing_columns": missing_columns,
        "duplicate_rows": int(frame.duplicated().sum()),
        "null_counts": frame.isna().sum().astype(int).to_dict(),
        "negative_value_counts": negative_value_columns,
        "class_distribution": frame[TARGET_COLUMN].value_counts(dropna=False).astype(int).to_dict()
        if TARGET_COLUMN in frame.columns
        else {},
        "great_expectations": run_optional_great_expectations(frame),
    }

    known_type_ratio = float(frame["type"].isin(ALLOWED_TRANSACTION_TYPES).mean()) if "type" in frame.columns else 0.0
    report["known_type_ratio"] = known_type_ratio
    report["passed"] = report["passed"] and known_type_ratio == 1.0 and report["duplicate_rows"] == 0

    report_path = write_json(report, data_config["validation_report"])
    LOGGER.info("Validation report written to %s", report_path)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Validate the raw fraud dataset.")
    parser.add_argument("--config", default="config/config.yaml")
    args = parser.parse_args()

    validate_dataset(config_path=args.config)


if __name__ == "__main__":
    main()
