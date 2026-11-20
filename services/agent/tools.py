"""
Investigation tools (AI-13): what an investigator - a person or an agent - looks up about a transaction under suspicion.

Each tool is a plain function with typed arguments and a JSON-ready result, so the same code serves the MCP server
(AI-14) and the investigation agent's tool calls (AI-12). A lookup that finds nothing says so with "found": false - never
an empty result a caller could mistake for a clean record.
"""

import psycopg
from psycopg.rows import dict_row
from pydantic import ValidationError

from services.agent.guardrails import screen_document
from services.api.main import DATABASE, ScoreRequest, score
from services.knowledge import rag
from services.knowledge.index import search


def _db() -> psycopg.Connection:
    return psycopg.connect(DATABASE, row_factory=dict_row)


def transaction_lookup(transaction_id: str) -> dict:
    """One transaction as the pipeline saw it: its customer, the features the model scored, the outcome, and the case it
    opened, if any."""
    with _db() as db:
        row = db.execute(
            "SELECT t.transaction_id, t.customer_id, t.features, t.score, t.decision, t.reasons, t.scored_at,"
            " c.id AS case_id, c.status AS case_status"
            " FROM transactions t LEFT JOIN cases c ON c.transaction_id = t.transaction_id"
            " WHERE t.transaction_id = %s", (transaction_id,)).fetchone()
    if row is None:
        return {"found": False, "transaction_id": transaction_id}
    return {"found": True, **row, "scored_at": row["scored_at"].isoformat()}


def customer_lookup(customer_id: str, recent: int = 10) -> dict:
    """A customer's history: how many transactions and how many declined, their cases, and the most recent transactions."""
    recent = max(1, min(recent, 50))
    with _db() as db:
        summary = db.execute(
            "SELECT count(*) AS transactions, count(*) FILTER (WHERE decision = 'DECLINE') AS declined,"
            " round(avg(score)) AS average_score, min(scored_at) AS first_seen, max(scored_at) AS last_seen"
            " FROM transactions WHERE customer_id = %s", (customer_id,)).fetchone()
        if summary["transactions"] == 0:
            return {"found": False, "customer_id": customer_id}
        transactions = db.execute(
            "SELECT transaction_id, score, decision, (features->>'amount_minor')::bigint AS amount_minor, scored_at"
            " FROM transactions WHERE customer_id = %s ORDER BY scored_at DESC, transaction_id LIMIT %s",
            (customer_id, recent)).fetchall()
        cases = db.execute(
            "SELECT c.id, c.transaction_id, c.score, c.status FROM cases c"
            " JOIN transactions t ON t.transaction_id = c.transaction_id WHERE t.customer_id = %s ORDER BY c.id",
            (customer_id,)).fetchall()
    return {
        "found": True,
        "customer_id": customer_id,
        "transactions": summary["transactions"],
        "declined": summary["declined"],
        "average_score": int(summary["average_score"]),
        "first_seen": summary["first_seen"].isoformat(),
        "last_seen": summary["last_seen"].isoformat(),
        "cases": cases,
        "recent": [{**transaction, "scored_at": transaction["scored_at"].isoformat()} for transaction in transactions],
    }


def risk_lookup(features: dict) -> dict:
    """The deployed model's view of a set of features: the same score, decision and reasons as POST /score. It answers
    "what would change the outcome" - the same transaction on a known device, say, or from an older account."""
    try:
        request = ScoreRequest(**features)
    except ValidationError as invalid:
        return {"error": "invalid features",
                "problems": [f"{'.'.join(map(str, problem['loc']))}: {problem['msg']}" for problem in invalid.errors()]}
    return score(request).model_dump()


def policy_search(query: str) -> dict:
    """The fraud policies and runbooks that speak to a question, closest first, each with the id to cite it by in square
    brackets, like [policy-velocity]. Only passages above the evidence floor come back; none means nothing applies."""
    hits = [hit for hit in search(query, 3, rag.KINDS)
            if hit["score"] >= rag.FLOOR and screen_document(hit["text"], hit["source"])["allowed"]]
    return {"query": query, "passages": [{"cite": hit["source"], "title": hit["title"], "section": hit["section"],
                                          "text": hit["text"], "score": hit["score"]} for hit in hits]}
