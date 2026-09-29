"""
Scores transactions over HTTP.

    uvicorn services.api.main:app --port 8000

Serves the model trained by `services/ml/train.py`, and answers in the shape FinCore's
`FraudScreening` port expects — so the two projects meet at a contract rather than by coincidence.
Point FinCore at this with `--fincore.fraud.url=http://localhost:8000/score` and its circuit breaker
is protecting something real.
"""

import os
import pathlib
from datetime import datetime
from typing import Literal

import joblib
import pandas as pd
import psycopg
from fastapi import FastAPI, HTTPException, Query
from psycopg.rows import dict_row
from pydantic import BaseModel, Field

MODEL_PATH = pathlib.Path("models/fraud.joblib")
# The compose database's synthetic local login by default; anywhere else, FINSIGHT_DB says where the cases live.
DATABASE = os.environ.get("FINSIGHT_DB", "postgresql://finsight:finsight@localhost:5435/finsight")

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


class Case(BaseModel):
    id: int
    transaction_id: str
    score: int
    decision: Literal["APPROVE", "DECLINE"]
    reasons: list[str]
    status: str
    opened_at: datetime


CASE_COLUMNS = "id, transaction_id, score, decision, reasons, status, opened_at"


def cases_db() -> psycopg.Connection:
    """A database that is down is a 503 - the same answer as a missing model - rather than a stack trace."""
    try:
        # ponytail: a connection per request; a pool once the API sees real traffic.
        return psycopg.connect(DATABASE, row_factory=dict_row)
    except psycopg.OperationalError as down:
        raise HTTPException(503, "the cases database is unavailable") from down


@app.get("/cases", response_model=list[Case])
def cases(status: str = "OPEN", limit: int = Query(50, ge=1, le=500)) -> list[dict]:
    """The analyst's queue (AI-07): cases in one status, highest score first."""
    with cases_db() as db:
        return db.execute(f"SELECT {CASE_COLUMNS} FROM cases WHERE status = %s ORDER BY score DESC, opened_at LIMIT %s",
                          (status, limit)).fetchall()


@app.get("/cases/{case_id}", response_model=Case)
def case(case_id: int) -> dict:
    with cases_db() as db:
        row = db.execute(f"SELECT {CASE_COLUMNS} FROM cases WHERE id = %s", (case_id,)).fetchone()
    if row is None:
        raise HTTPException(404, f"no case {case_id}")
    return row
