from __future__ import annotations

from pydantic import BaseModel, Field


class TransactionRequest(BaseModel):
    step: int = Field(..., ge=0)
    type: str
    amount: float = Field(..., ge=0.0)
    oldbalanceOrg: float = Field(..., ge=0.0)
    newbalanceOrig: float = Field(..., ge=0.0)
    oldbalanceDest: float = Field(..., ge=0.0)
    newbalanceDest: float = Field(..., ge=0.0)


class PredictionResponse(TransactionRequest):
    fraud_probability: float
    fraud_prediction: int
