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
from fastapi import FastAPI, HTTPException, Query, Response
from prometheus_client import CONTENT_TYPE_LATEST, Counter, Histogram, generate_latest
from psycopg.rows import dict_row
from pydantic import BaseModel, Field
from qdrant_client.http.exceptions import ResponseHandlingException, UnexpectedResponse

from services.knowledge import rag
from services.llm import ollama as llm

MODEL_PATH = pathlib.Path("models/fraud.joblib")
# The compose database's synthetic local login by default; anywhere else, FINSIGHT_DB says where the cases live. The
# address is 127.0.0.1, not localhost: compose publishes Postgres on 127.0.0.1 only, localhost resolves to ::1 first on
# this machine, and libpq waited 130 seconds for that attempt to time out on every connection before trying 127.0.0.1.
DATABASE = os.environ.get("FINSIGHT_DB", "postgresql://finsight:finsight@127.0.0.1:5435/finsight")

# Scoring time and outcomes (AI-19), recorded wherever score() runs: the API here, or the streaming scorer that imports
# it. The buckets are fine from 20 to 300 ms, where scoring was measured: about 40 ms with one process scoring, and
# 100-240 ms with the API and the scorer scoring at once. A quantile is interpolated inside its bucket, so a wide bucket
# there would report numbers the data never had.
SCORING_SECONDS = Histogram("finsight_scoring_seconds", "Time to score one transaction, features in to decision out",
                            buckets=(0.005, 0.01, 0.02, 0.03, 0.04, 0.05, 0.06, 0.08, 0.1, 0.125, 0.15, 0.175, 0.2,
                                     0.25, 0.3, 0.4, 0.5, 1.0))
SCORED = Counter("finsight_scored_total", "Transactions scored, by decision", ["decision"])

# Language-model calls (AI-19): tokens in and out and time, by model, and what became of each explanation asked for. The
# buckets are wide on purpose: a local model answers in seconds, and takes longer when it has to load first.
LLM_TOKENS = Counter("finsight_llm_tokens_total", "Tokens through the language model, by model and direction",
                     ["model", "direction"])
LLM_SECONDS = Histogram("finsight_llm_seconds", "Time for one language-model call, loading included", ["model"],
                        buckets=(0.5, 1, 2, 3, 4, 6, 8, 12, 16, 24, 32, 64))
LLM_COST = Counter("finsight_llm_cost_total", "Cost of the calls at FINSIGHT_LLM_PRICE_PER_1K_TOKENS", ["model"])
EXPLANATIONS = Counter("finsight_explanations_total", "Explanations asked for, by outcome", ["outcome"])
# A local model has no price per token, so the default is 0; set a hosted model's rate to see what the same calls cost.
PRICE_PER_1K_TOKENS = float(os.environ.get("FINSIGHT_LLM_PRICE_PER_1K_TOKENS", "0"))


def record_llm(usage: dict) -> None:
    """One language-model call's tokens, time and cost, into the metrics above."""
    LLM_TOKENS.labels(usage["model"], "prompt").inc(usage["prompt_tokens"])
    LLM_TOKENS.labels(usage["model"], "completion").inc(usage["completion_tokens"])
    LLM_SECONDS.labels(usage["model"]).observe(usage["seconds"])
    LLM_COST.labels(usage["model"]).inc((usage["prompt_tokens"] + usage["completion_tokens"]) / 1000 * PRICE_PER_1K_TOKENS)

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


@app.get("/metrics", include_in_schema=False)
def metrics() -> Response:
    """Prometheus's view of this process (AI-19). Tokens and cost join these once there is a language model to count."""
    return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)


@app.post("/score", response_model=ScoreResponse)
def score(request: ScoreRequest) -> ScoreResponse:
    bundle = model_bundle()
    # Timed and counted here, the one place both the API and the streaming scorer score a transaction (AI-19).
    with SCORING_SECONDS.time():
        frame = pd.DataFrame([[getattr(request, name) for name in bundle["features"]]],
                             columns=bundle["features"])

        probability = float(bundle["model"].predict_proba(frame)[0][1])
        threshold = bundle["threshold"]
        decision = "DECLINE" if probability >= threshold else "APPROVE"

        response = ScoreResponse(
            score=int(round(probability * 100)),
            decision=decision,
            reasons=explain(request, probability, threshold),
        )
    SCORED.labels(decision).inc()
    return response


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


@app.get("/cases/{case_id}/evidence")
def case_evidence(case_id: int) -> dict:
    """Retrieval before generation (AI-10): the policy passages this case's reasons rest on, and the prompt a model will
    be given - or a refusal, when no policy speaks to them."""
    found = case(case_id)
    try:
        return {"case_id": case_id, **rag.gather(found["reasons"])}
    except (ResponseHandlingException, UnexpectedResponse) as down:  # Qdrant not running, or the index never built
        raise HTTPException(503, "the knowledge index is unavailable") from down


@app.post("/cases/{case_id}/explanation")
def case_explanation(case_id: int) -> dict:
    """The case explained by the local model from its evidence alone (AI-10): refused when there is no evidence, withheld
    when the explanation fails the output check (AI-16). Tokens, time and cost go to Prometheus (AI-19)."""
    found = case(case_id)
    try:
        result = rag.explain(found["reasons"])
    except (ResponseHandlingException, UnexpectedResponse) as down:
        raise HTTPException(503, "the knowledge index is unavailable") from down
    except llm.Unavailable as down:
        raise HTTPException(503, f"the language model is unavailable: {down}") from down

    outcome = "refused" if result["refusal"] else "explained" if result["explanation"] else "withheld"
    EXPLANATIONS.labels(outcome).inc()
    if result["usage"]:
        record_llm(result["usage"])
    result.pop("draft")  # a withheld draft stays out of the analyst's sight
    return {"case_id": case_id, "outcome": outcome, **result}


@app.post("/cases/{case_id}/investigation")
def case_investigation(case_id: int) -> dict:
    """The investigation agent on this case (AI-12): every tool call it made, and its cited report with one
    recommendation - withheld if it fails the output check. The analyst still decides, with POST /cases/{id}/review."""
    # Imported here rather than at the top: the agent's tools score through this module, so a top-level import is a cycle.
    from services.agent import investigate

    found = case(case_id)
    try:
        result = investigate.run(found)
    except (ResponseHandlingException, UnexpectedResponse) as down:
        raise HTTPException(503, "the knowledge index is unavailable") from down
    except llm.Unavailable as down:
        raise HTTPException(503, f"the language model is unavailable: {down}") from down
    for usage in result["calls"]:
        record_llm(usage)
    result.pop("draft")  # as with explanations: a withheld report stays out of sight
    return {"case_id": case_id, **result}


# Human review (AI-15): each action moves a case only from the statuses listed. Anything else is refused, not repaired.
TRANSITIONS = {
    "APPROVE": ("APPROVED", ("OPEN", "ESCALATED")),
    "REJECT": ("REJECTED", ("OPEN", "ESCALATED")),
    "ESCALATE": ("ESCALATED", ("OPEN",)),
}


class Review(BaseModel):
    action: Literal["APPROVE", "REJECT", "ESCALATE"]
    # Who, as the reviewer gives it. There is no sign-in here yet, so this records a name rather than proving one.
    reviewer: str = Field(pattern=r"^[^@\s]+@[^@\s]+$")
    reason: str = Field(pattern=r"\S", max_length=2000)


class CaseReview(BaseModel):
    action: str
    from_status: str
    to_status: str
    reviewer: str
    reason: str
    reviewed_at: datetime


@app.post("/cases/{case_id}/review", response_model=Case)
def review(case_id: int, decision: Review) -> dict:
    to_status, allowed_from = TRANSITIONS[decision.action]
    with cases_db() as db, db.transaction():
        # The row stays locked until the transaction ends, so two reviewers acting on one case at the same moment cannot
        # both move it: the second reads the status the first left behind.
        current = db.execute("SELECT status FROM cases WHERE id = %s FOR UPDATE", (case_id,)).fetchone()
        if current is None:
            raise HTTPException(404, f"no case {case_id}")
        if current["status"] not in allowed_from:
            raise HTTPException(409, f"case {case_id} is {current['status']}; {decision.action} is allowed from "
                                     f"{' or '.join(allowed_from)}")
        db.execute("INSERT INTO case_reviews (case_id, action, from_status, to_status, reviewer, reason)"
                   " VALUES (%s, %s, %s, %s, %s, %s)",
                   (case_id, decision.action, current["status"], to_status, decision.reviewer, decision.reason))
        return db.execute(f"UPDATE cases SET status = %s WHERE id = %s RETURNING {CASE_COLUMNS}",
                          (to_status, case_id)).fetchone()


@app.get("/cases/{case_id}/reviews", response_model=list[CaseReview])
def reviews(case_id: int) -> list[dict]:
    """A case's decisions, oldest first: who moved it, from where to where, and why."""
    with cases_db() as db:
        if db.execute("SELECT 1 FROM cases WHERE id = %s", (case_id,)).fetchone() is None:
            raise HTTPException(404, f"no case {case_id}")
        return db.execute("SELECT action, from_status, to_status, reviewer, reason, reviewed_at FROM case_reviews"
                          " WHERE case_id = %s ORDER BY reviewed_at, id", (case_id,)).fetchall()
