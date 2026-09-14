# ADR-0001: Python and FastAPI for the ML and agent services, not Java

- Status: accepted
- Decided: in the 2026-09-09 build plan; in effect since AI-01
- Written: 2026-09-13, after the fact

## Context

Every other project in this portfolio is Java 21 and Spring Boot. This one generates a dataset, trains and evaluates a
fraud model and serves it, with retrieval and agent workflows planned on top. The libraries for that work - scikit-learn
and pandas now, LangGraph and the LLM and embedding clients later - are Python-first; their Java counterparts are
thinner, later, or wrappers.

## Decision

Data generation and training are Python 3.12 scripts (`services/ml/generate_data.py`, `services/ml/train.py`), and the
scoring service is FastAPI with Pydantic request and response models (`services/api/main.py`), which gives typed
contracts and a generated OpenAPI description. This is the portfolio's deliberate exception to its Java baseline.

## Consequences

- Two toolchains across the portfolio: a virtual environment and `requirements.txt` here, Maven everywhere else.
- Anything this project shares with the Java projects crosses a process boundary - HTTP or Kafka - rather than a
  library call.
- The Java projects' conventions - problem-details errors, correlation ids, the SpringForge starters - do not carry
  over; where they matter here they have to be rebuilt in FastAPI.
