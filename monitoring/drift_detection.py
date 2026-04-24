from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.features.feature_engineering import BASE_COLUMNS, NUMERIC_FEATURES, build_features
from src.utils.helpers import get_logger, load_config, project_path, write_json


LOGGER = get_logger(__name__)


def calculate_psi(reference: pd.Series, current: pd.Series, bins: int = 10) -> float:
    reference_values = reference.replace([np.inf, -np.inf], np.nan).dropna().astype(float)
    current_values = current.replace([np.inf, -np.inf], np.nan).dropna().astype(float)

    if reference_values.empty or current_values.empty:
        return 0.0

    breakpoints = np.unique(np.quantile(reference_values, np.linspace(0, 1, bins + 1)))
    if len(breakpoints) < 3:
        return 0.0

    reference_hist = np.histogram(reference_values, bins=breakpoints)[0] / len(reference_values)
    current_hist = np.histogram(current_values, bins=breakpoints)[0] / len(current_values)

    reference_hist = np.clip(reference_hist, 1e-6, None)
    current_hist = np.clip(current_hist, 1e-6, None)
    return float(np.sum((current_hist - reference_hist) * np.log(current_hist / reference_hist)))


def read_live_transactions(log_path: Path) -> pd.DataFrame:
    if not log_path.exists():
        return pd.DataFrame(columns=BASE_COLUMNS)

    rows = []
    with log_path.open("r", encoding="utf-8") as file_pointer:
        for line in file_pointer:
            payload = json.loads(line)
            transaction = payload.get("transaction", payload)
            rows.append({column: transaction[column] for column in BASE_COLUMNS if column in transaction})

    return pd.DataFrame(rows)


def run_optional_evidently(reference_frame: pd.DataFrame, current_frame: pd.DataFrame) -> dict[str, Any]:
    try:
        from evidently import Report
        from evidently.metric_preset import DataDriftPreset

        report = Report(metrics=[DataDriftPreset()])
        report.run(reference_data=reference_frame, current_data=current_frame)
        return {"available": True, "summary": report.as_dict()}
    except Exception as exc:  # pragma: no cover - optional integration
        return {"available": False, "error": str(exc)}


def detect_drift(config_path: str = "config/config.yaml", current_data_path: str | None = None) -> dict[str, Any]:
    config = load_config(config_path)
    data_config = config["data"]
    monitoring_config = config["monitoring"]
    model_config = config["model"]

    reference_frame = pd.read_csv(data_config["reference_path"])
    current_raw = (
        pd.read_csv(current_data_path)
        if current_data_path
        else read_live_transactions(project_path(model_config["live_predictions_path"]))
    )

    if current_raw.empty:
        report = {
            "available_rows": 0,
            "psi_scores": {},
            "drift_detected": False,
            "should_retrain": False,
            "reason": "No current production data available.",
        }
        write_json(report, monitoring_config["drift_report_path"])
        return report

    current_frame = build_features(current_raw, include_target=False)
    shared_columns = [column for column in NUMERIC_FEATURES if column in current_frame.columns and column in reference_frame.columns]
    psi_scores = {
        column: calculate_psi(reference_frame[column], current_frame[column])
        for column in shared_columns
    }

    max_psi = max(psi_scores.values(), default=0.0)
    drift_detected = max_psi >= monitoring_config["psi_threshold"]
    should_retrain = drift_detected or len(current_frame) >= monitoring_config["retrain_min_new_rows"]
    report = {
        "available_rows": int(len(current_frame)),
        "psi_scores": psi_scores,
        "max_psi": max_psi,
        "drift_detected": drift_detected,
        "should_retrain": should_retrain,
        "evidently": run_optional_evidently(reference_frame[shared_columns], current_frame[shared_columns]),
    }

    write_json(report, monitoring_config["drift_report_path"])
    LOGGER.info("Drift report written with max_psi=%s", max_psi)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Detect feature drift from live transactions.")
    parser.add_argument("--config", default="config/config.yaml")
    parser.add_argument("--current-data", default=None)
    args = parser.parse_args()

    detect_drift(config_path=args.config, current_data_path=args.current_data)


if __name__ == "__main__":
    main()
