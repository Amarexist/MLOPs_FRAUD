from __future__ import annotations

from fastapi.testclient import TestClient

from api.app import create_app


def test_predict_endpoint_returns_classification(trained_project: dict[str, str]) -> None:
    app = create_app(config_path=trained_project["config_path"])
    client = TestClient(app)

    response = client.post(
        "/predict",
        json={
            "step": 501,
            "type": "TRANSFER",
            "amount": 190000.0,
            "oldbalanceOrg": 210000.0,
            "newbalanceOrig": 20000.0,
            "oldbalanceDest": 1000.0,
            "newbalanceDest": 191000.0,
        },
    )

    assert response.status_code == 200
    payload = response.json()
    assert "fraud_probability" in payload
    assert payload["fraud_prediction"] in {0, 1}
