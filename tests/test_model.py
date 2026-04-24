from __future__ import annotations

from src.inference.predict import FraudPredictor
from src.training.evaluate import evaluate_model_artifacts


def test_training_and_evaluation_pipeline(trained_project: dict[str, str]) -> None:
    evaluation_report = evaluate_model_artifacts(trained_project["config_path"])

    assert "test" in evaluation_report
    assert 0.0 <= evaluation_report["test"]["roc_auc"] <= 1.0


def test_predictor_returns_probability(trained_project: dict[str, str]) -> None:
    predictor = FraudPredictor(config_path=trained_project["config_path"])
    result = predictor.predict_record(
        {
            "step": 999,
            "type": "TRANSFER",
            "amount": 220000.0,
            "oldbalanceOrg": 250000.0,
            "newbalanceOrig": 30000.0,
            "oldbalanceDest": 4000.0,
            "newbalanceDest": 224000.0,
        }
    )

    assert 0.0 <= result["fraud_probability"] <= 1.0
    assert result["fraud_prediction"] in {0, 1}
