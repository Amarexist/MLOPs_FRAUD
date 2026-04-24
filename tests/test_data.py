from __future__ import annotations

import pandas as pd

from src.features.feature_engineering import MODEL_FEATURES, build_features
from src.validation.validate import validate_dataset


def test_validate_dataset_passes_for_synthetic_data(temp_project: dict[str, str]) -> None:
    report = validate_dataset(temp_project["config_path"])

    assert report["passed"] is True
    assert report["row_count"] == 80
    assert report["missing_columns"] == []


def test_build_features_generates_model_columns() -> None:
    raw_frame = pd.DataFrame(
        [
            {
                "step": 42,
                "type": "TRANSFER",
                "amount": 80000.0,
                "oldbalanceOrg": 90000.0,
                "newbalanceOrig": 10000.0,
                "oldbalanceDest": 5000.0,
                "newbalanceDest": 85000.0,
                "isFraud": 1,
            }
        ]
    )

    feature_frame = build_features(raw_frame)

    assert set(MODEL_FEATURES).issubset(feature_frame.columns)
    assert feature_frame["cash_like_transaction"].iloc[0] == 1
