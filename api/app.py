from __future__ import annotations

from pathlib import Path

import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware 
from fastapi.responses import RedirectResponse
from fastapi.staticfiles import StaticFiles

from api.schema import PredictionResponse, TransactionRequest
from src.inference.predict import FraudPredictor


def create_app(
    config_path: str = "config/config.yaml",
    model_path: str | None = None,
    threshold_path: str | None = None,
) -> FastAPI:
    static_dir = Path(__file__).parent / "static"
    predictor = FraudPredictor(
        config_path=config_path,
        model_path=model_path,
        threshold_path=threshold_path,
        raise_on_missing_model=False,
    )

    app = FastAPI(title="Fraud Detection API", version="0.1.0")
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=False,
        allow_methods=["*"],
        allow_headers=["*"],
    )
    app.mount("/static", StaticFiles(directory=str(static_dir)), name="static")

    @app.get("/", include_in_schema=False)
    def home() -> RedirectResponse:
        return RedirectResponse(url="/static/index.html")

    @app.get("/health")
    def health() -> dict[str, str]:
        return {"status": "ok" if predictor.is_ready() else "model_unavailable"}

    @app.post("/predict", response_model=PredictionResponse)
    def predict(transaction: TransactionRequest) -> PredictionResponse:
        if not predictor.is_ready():
            raise HTTPException(status_code=503, detail="Model is not ready. Run the training pipeline first.")

        result = predictor.predict_record(transaction.model_dump())
        return PredictionResponse(**result)

    @app.post("/predict/batch", response_model=list[PredictionResponse])
    def predict_batch(transactions: list[TransactionRequest]) -> list[PredictionResponse]:
        if not predictor.is_ready():
            raise HTTPException(status_code=503, detail="Model is not ready. Run the training pipeline first.")

        batch_frame = pd.DataFrame([transaction.model_dump() for transaction in transactions])
        result_frame = predictor.predict_dataframe(batch_frame)
        return [PredictionResponse(**row) for row in result_frame.to_dict(orient="records")]

    return app


app = create_app()
