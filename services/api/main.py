"""
Scores transactions over HTTP.

    uvicorn services.api.main:app --port 8000

Serves the model trained by `services/ml/train.py`, and answers in the shape FinCore's
`FraudScreening` port expects — so the two projects meet at a contract rather than by coincidence.
Point FinCore at this with `--fincore.fraud.url=http://localhost:8000/score` and its circuit breaker
is protecting something real.
"""

import pathlib
from typing import Literal

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

MODEL_PATH = pathlib.Path("models/fraud.joblib")

app = FastAPI(title="FinSight AI", version="0.1.0")

_bundle: dict | None = None


def model_bundle() -> dict:
    """Loaded once, lazily. A missing model is a 503 rather than a crash at import time, so the
    container starts and reports itself unhealthy instead of restart-looping."""
    global _bundle
    if _bundle is None:
        if not MODEL_PATH.exists():
            raise HTTPException(503, f"no model at {MODEL_PATH} - run services/ml/train.py first")
        _bundle = joblib.load(MODEL_PATH)
    return _bundle


class ScoreRequest(BaseModel):
    """The features the model was trained on. Names match FinCore's request where they overlap."""

    amount_minor: int = Field(ge=0)
    velocity_1h: int = Field(ge=0, default=0)
    geo_distance_km: float = Field(ge=0, default=0.0)
    amount_zscore: float = 0.0
    account_age_days: float = Field(ge=0, default=365.0)
    hour_of_day: int = Field(ge=0, le=23, default=12)
    is_new_device: int = Field(ge=0, le=1, default=0)


class ScoreResponse(BaseModel):
    score: int
    decision: Literal["APPROVE", "DECLINE"]
    reasons: list[str]


@app.get("/health")
def health() -> dict:
    return {"status": "UP", "model_loaded": MODEL_PATH.exists()}


@app.post("/score", response_model=ScoreResponse)
def score(request: ScoreRequest) -> ScoreResponse:
    bundle = model_bundle()
    frame = pd.DataFrame([[getattr(request, name) for name in bundle["features"]]],
                         columns=bundle["features"])

    probability = float(bundle["model"].predict_proba(frame)[0][1])
    threshold = bundle["threshold"]
    decision = "DECLINE" if probability >= threshold else "APPROVE"

    return ScoreResponse(
        score=int(round(probability * 100)),
        decision=decision,
        reasons=explain(request, probability, threshold),
    )


def explain(request: ScoreRequest, probability: float, threshold: float) -> list[str]:
    """Turns a probability into something an analyst can act on.

    A score by itself tells nobody why. These are the model's strongest features stated in plain
    language when they are unusual - not a SHAP decomposition, and honest about being a rule of
    thumb over the same signals rather than a true attribution."""
    reasons = []
    if request.geo_distance_km > 200:
        reasons.append(f"{request.geo_distance_km:.0f}km from the customer's usual location")
    if request.velocity_1h >= 4:
        reasons.append(f"{request.velocity_1h} transactions in the last hour")
    if request.account_age_days < 60:
        reasons.append(f"account is only {request.account_age_days:.0f} days old")
    if request.amount_zscore > 2:
        reasons.append(f"amount is {request.amount_zscore:.1f} standard deviations above normal")
    if request.is_new_device:
        reasons.append("first time this device has been seen")
    if not reasons:
        reasons.append("nothing unusual in the signals")

    reasons.append(f"model probability {probability:.3f} against a threshold of {threshold:.3f}")
    return reasons
