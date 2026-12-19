# FinSight AI

Fraud investigation tooling that runs offline. A scikit-learn model scores a synthetic transaction stream from Kafka,
suspicious transactions become cases in PostgreSQL, and each case can be explained: the relevant policy and runbook
passages are retrieved from Qdrant, a local language model (qwen2.5:3b on Ollama) writes an explanation from that
evidence with citations, and a LangGraph agent can look up more before writing a report. Guardrails check what goes
into and out of the model, a person makes the decision, and the model, the retrieval, the explanations and the prompts
are all evaluated, with the results kept in the repository.

All data is synthetic. No real transactions or customers are involved.

## Why

A fraud score on its own ("risk 87") doesn't tell an analyst why a transaction looks wrong, which policy applies or what
to do next. This project attaches the evidence and a draft explanation to each case, checks that explanation before
anyone reads it, and leaves the decision with a person.

## How it works

```mermaid
flowchart LR
    producer[Synthetic producer] --> tx[[transactions]]
    tx --> scorer[Scorer]
    scorer --> scored[[transactions.scored]]
    scorer --> rejected[[transactions.rejected]]
    scored --> opener[Case opener]
    opener --> pg[(PostgreSQL)]
    api[FastAPI] --> pg
    api --> qdrant[(Qdrant)]
    api --> ollama[Ollama, qwen2.5:3b]
    api --> agent[LangGraph agent]
    agent --> tools[Lookup tools]
    mcp[MCP server] --> tools
    analyst[Analyst] --> api
    prom[Prometheus] -.-> api
    prom -.-> scorer
```

1. `services/ml/generate_data.py` writes 50,000 synthetic transactions with 0.77% fraud. `train.py` trains a random
   forest with balanced class weights on seven features (amount, transactions in the last hour, distance from the
   customer's usual location, the amount's z-score against their own history, account age, hour of day, new device)
   and picks the decision threshold from the precision-recall curve.
2. `POST /score` returns a score from 0 to 100, APPROVE or DECLINE, and reasons in plain language. Its request and
   response match the fraud-screening port of FinCore, another project in this portfolio, so FinCore can call this
   model with `--fincore.fraud.url=http://localhost:8000/score`.
3. The scorer consumes the `transactions` topic, publishes each outcome to `transactions.scored`, and sends anything it
   can't score to `transactions.rejected` with the reason. Delivery is at least once.
4. The case opener opens a case for every decline, and for approvals scoring 40 or more so near misses reach a person
   as well. Opening is idempotent by transaction id, so replays never open a second case.
5. `services/knowledge/ingest.py` splits 8 synthetic documents (4 fraud policies, 3 runbooks and 1 forwarded customer
   message) into 25 chunks by section, each with a citation id. Personal data is redacted on the way in, and a chunk
   that reads like instructions to a model is quarantined. The customer message contains one such planted instruction.
6. `index.py` embeds the chunks with BAAI/bge-small-en-v1.5 through fastembed (a quantised ONNX model of about 64 MB,
   run on the CPU) and stores them in Qdrant. `GET /cases/{id}/evidence` returns up to two passages per reason above a
   similarity floor of 0.6, lists the reasons no passage covers, and refuses a case with no evidence at all.
7. `POST /cases/{id}/explanation` has the local model explain the case from that evidence alone. The draft goes through
   an output check and is either returned or withheld with the problems listed.
8. `POST /cases/{id}/investigation` runs the agent, a LangGraph graph with four nodes: gather, think, act and report.
   The pipeline gathers the transaction, the customer's history and the policies for each reason; the model can then
   ask for more, one tool call at a time; and the report goes through the output check, with one chance to fix what
   the check found.
9. The lookup tools (`transaction_lookup`, `customer_lookup`, `risk_lookup` and `policy_search`) are plain functions in
   `services/agent/tools.py`, also served over MCP on stdio for any MCP client.
10. An analyst approves (legitimate), rejects (fraud confirmed) or escalates each case with a reason. Moves outside the
    allowed transitions get 409, and when two reviewers act at once, one succeeds and the other is refused.
11. `export_feedback.py` turns closed cases into labelled rows beside the model's score: a rejected case counts as fraud
    and an approved one as a false alarm, while open and escalated cases are left out.
12. Prometheus scrapes the API and the scorer for scoring time and decisions, and for the tokens, time and cost of every
    model call. Cost stays zero for a local model unless a price per 1,000 tokens is configured.

## Guardrails

Rule-based, in `services/agent/guardrails.py`:

- `redact` removes emails, card numbers (Luhn-checked), IBANs (checksum-checked) and international phone numbers
- `screen_document` refuses retrieved text that reads as instructions to the model
- `check_output` stops an explanation that leaks personal data or a credential, recommends anything other than release,
  hold, escalate or request documents, or cites a source it wasn't given

They were tested against planted inputs. Two gaps turned up and were fixed: a line break could hide a match, and the
action check missed inflected verbs such as "closing the account" until a tampered prompt produced one.

## Results

Measured on one Windows laptop (Intel i7-9750H, 16 GB). The language model ran on the CPU inside Docker, which couldn't
reach the GPU, so model timings are slow. Result files are in [`evaluation/`](evaluation/).

### Model, on 12,500 held-out rows

| Metric | Value |
|---|---|
| PR-AUC | 0.9794 |
| ROC-AUC | 0.9996 |
| Precision / recall | 0.978 / 0.938 |
| Frauds caught | 90 of 96, with 2 false alarms among 12,404 legitimate transactions |

The most important features were `geo_distance_km` (0.30), `velocity_1h` (0.28) and `account_age_days` (0.20).

These numbers describe the synthetic generator, which separates fraud from normal traffic far more cleanly than real
data does. On real transactions, a PR-AUC this high would more likely mean a leak than a great model. Accuracy isn't
used as the headline: with 0.77% fraud, predicting "never fraud" is already 99.2% accurate.

### Models compared on the same rows

| Model | PR-AUC | ROC-AUC | Precision | Recall | Fit | One row |
|---|---|---|---|---|---|---|
| Random forest (deployed) | 0.9794 | 0.9996 | 0.978 | 0.938 | 0.92 s | 40.8 ms |
| Histogram gradient boosting | 0.9718 | 0.9995 | 0.968 | 0.938 | 0.83 s | 5.1 ms |
| Logistic regression | 0.9784 | 0.9994 | 0.989 | 0.948 | 0.26 s | 0.94 ms |

With 96 frauds in the test rows, the quality differences come down to one or two transactions, which is noise. Latency
is the real difference: the forest spends 40.8 ms on one row, most of what the stream spends per event. Each model's
threshold was picked on the test rows, which flatters all three equally.

### Streaming and cases

- 2,000 of 2,000 transactions were scored across a scorer that was hard-killed mid-run: none lost, one scored twice,
  and 2 malformed events rejected. The replacement scorer got the partition back 40 s later and carried on from the last
  committed offset.
- Scoring took a median of 41.8 ms per event (p95 57.4 ms) with the scorer running alone.
- 13 of the 2,000 transactions opened a case, one each, and replaying the whole stream opened none twice.

### Retrieval

- 12 test queries: the right source first for 11 and in the top three for all 12, at a median of 18.9 ms per search,
  embedding the query included.
- A fixed set of 34 questions, 30 that the documents answer and 4 that they don't: the right document first for 26 of
  30 and in the top three for 29, mean reciprocal rank 0.919. Every answerable question got evidence above the floor and
  none of the unanswerable ones did; 46 of the 58 passages returned came from a right document.

### Explanations

- 7 real cases: 5 explained and 2 withheld by the output check (both cited nothing, and one also recommended an action
  outside the allowed four). Median 30.8 s per explanation. The explanations that passed still made unsupported claims;
  one called 6 transactions "above the threshold of 8".
- 8 fixed evaluation cases: the one with no evidence was refused as expected. Of the other 7, 4 passed the output check
  and 3 were withheld for citing nothing. 5 of 24 paragraphs and list items carried a citation, 14 of 15 reasons were
  mentioned, and 28 of 31 claims were judged supported. The judge is the same 3B model, so every verdict is saved claim
  by claim in `evaluation/explanation-results.json` for checking by hand.
- The agent on two real cases: 181.7 s and 189.4 s of model time. One report passed the output check; the other still
  cited nothing after its rewrite.
- Over 9 explanation calls: 4,226 prompt tokens and 1,998 completion tokens, 29.7 s per call on average.

### Prompts compared on the same cases

| Prompt | Passed the output check | Pieces cited | Reasons mentioned | Claims supported (judged) | Median time |
|---|---|---|---|---|---|
| Cited prose (default) | 4 of 7 | 5 of 24 | 14 of 15 | 32 of 36 | 20.6 s |
| Reason by reason | 5 of 7 | 14 of 22 | 15 of 15 | 20 of 23 | 15.8 s |

The reason-by-reason prompt scored higher on everything except faithfulness, and it was not adopted. Read line by line,
its passing drafts mostly repeat a reason and a citation without saying what the evidence says, and once it invented two
citation ids, which the output check caught. With 7 explanations per prompt and outcomes that change between runs, one
extra pass isn't a finding either. The scores count citations and mentions; none of them yet measures whether a line
actually explains anything.

## A run, end to end

Scoring, with the model loaded from disk. A transaction far from home, on a new device, on a young account:

```
POST /score  {"amount_minor":489000,"velocity_1h":7,"geo_distance_km":2310.5,
              "amount_zscore":4.1,"account_age_days":12,"hour_of_day":3,"is_new_device":1}

{"score":100,"decision":"DECLINE","reasons":[
  "2310km from the customer's usual location",
  "7 transactions in the last hour",
  "account is only 12 days old",
  "amount is 4.1 standard deviations above normal",
  "first time this device has been seen",
  "model probability 1.000 against a threshold of 0.478"]}
```

An ordinary one comes back `{"score":0,"decision":"APPROVE","reasons":["nothing unusual in the signals", ...]}`.

The stream, with the producer, the scorer and the case opener each run in turn:

```
published 300 transactions, 3 of them fraudulent - which only data/stream-truth.csv knows
scored 300, rejected 0; scoring time per event: median 96.7 ms, p95 118.6 ms
recorded 300 transactions; opened 3 cases; 0 were already open;
  297 approvals below the threshold of 40; 0 unreadable

GET /cases
  case 1  score 99  OPEN  1878km from the customer's usual location
  case 2  score 93  OPEN  account is only 11 days old
  case 3  score 51  OPEN  account is only 27 days old
```

Three cases from three planted frauds, and nothing else opened. The knowledge base goes into Qdrant and answers
questions in the words an analyst would use rather than the words the policy uses:

```
python -m services.knowledge.index                 indexed 25 chunks into 'knowledge'
python -m services.knowledge.index --search "6 transactions in the last hour" --kind policy
  0.656  policy-velocity#thresholds-0        (Velocity: many transactions in a short time / Thresholds)
  0.632  policy-velocity#what-it-catches-0   (Velocity: many transactions in a short time / What it catches)
  0.625  policy-velocity#what-to-do-0        (Velocity: many transactions in a short time / What to do)
```

![The knowledge collection in Qdrant](docs/screenshots/qdrant-collection.png)

`GET /cases/1/evidence` matches each reason to the passages that speak to it, before any model is involved:

```
explained:
  1878km from the customer's usual location  -> policy-geo-anomaly#what-it-catches-0, #thresholds-0
  6 transactions in the last hour            -> policy-velocity#thresholds-0, #what-it-catches-0
  account is only 1 days old                 -> policy-new-device-and-young-account#what-to-do-0, #thresholds-0
  first time this device has been seen       -> policy-new-device-and-young-account#thresholds-0, #what-it-is-not-0
unexplained: []
```

Then `POST /cases/2/explanation` hands those passages to the local model. Two minutes later, on the CPU, it came back
`"outcome": "explained"`, meaning the draft passed the output check:

```
Based on the evidence provided, the transaction was flagged due to the following reasons:

1. Account is only 11 days old: This aligns with the policy [policy-new-device-and-young-account] which states
   that a new account ... raises the risk score.
2. Amount is 2.7 standard deviations above normal: This exceeds the threshold set by the policy
   [policy-high-value] which states that an amount more than two standard deviations above the customer's own
   spending raises the risk score.

Given these two points, the recommendation is to request documents confirming identity.
```

Every claim points at a citation the retrieval step supplied, and the recommendation is one of the four the output
check allows. A draft that cites nothing, leaks personal data, or recommends something else is withheld instead.

![The API's generated documentation](docs/screenshots/api-docs.png)

![Scoring counters in Prometheus](docs/screenshots/prometheus-scoring.png)

## Tech stack

| Area | Used |
|---|---|
| Machine learning | Python 3.12, scikit-learn 1.6, pandas, NumPy, joblib |
| API | FastAPI, Pydantic, Uvicorn |
| Streaming | Kafka 4.2 with confluent-kafka |
| Storage | PostgreSQL 18 with psycopg 3 |
| Retrieval | Qdrant 1.19, fastembed with BAAI/bge-small-en-v1.5 |
| Language model | Ollama 0.34 running qwen2.5:3b |
| Agent | LangGraph, MCP Python SDK |
| Telemetry | prometheus-client, Prometheus 3.1 |

## Running it

Needs Python 3.12 and Docker.

```bash
python -m venv .venv
source .venv/bin/activate          # .venv\Scripts\activate on Windows
python -m pip install -r requirements.txt
```

Data, model and the scoring API:

```bash
python services/ml/generate_data.py
python services/ml/train.py
python -m uvicorn services.api.main:app --port 8000
```

Infrastructure: Kafka, PostgreSQL, Prometheus, Qdrant and Ollama. PostgreSQL uses a synthetic local password (see
`.env.example`), and every port except Kafka's is bound to 127.0.0.1. The model is pulled once into a named volume.

```bash
docker compose up -d
docker compose exec ollama ollama pull qwen2.5:3b
```

The stream and the case opener, each in its own terminal:

```bash
python -m services.stream.scorer --metrics-port 9102
python -m services.cases.opener
python -m services.stream.producer --count 2000
```

The knowledge base:

```bash
python -m services.knowledge.ingest
python -m services.knowledge.index
python -m services.knowledge.index --search "6 transactions in the last hour" --kind policy
```

One case, end to end:

```bash
curl 127.0.0.1:8000/cases
curl 127.0.0.1:8000/cases/1/evidence
curl -X POST 127.0.0.1:8000/cases/1/explanation
curl -X POST 127.0.0.1:8000/cases/1/investigation
curl -X POST 127.0.0.1:8000/cases/1/review -H "content-type: application/json" \
  -d '{"action": "ESCALATE", "reviewer": "analyst@example.local", "reason": "New device on an old account."}'
```

Evaluations, the feedback export and the MCP server:

```bash
python -m services.ml.compare
python -m services.knowledge.evaluate
python -m services.knowledge.evaluate_explanations
python -m services.knowledge.compare_prompts
python -m services.cases.export_feedback
python -m services.agent.mcp_server      # an MCP client launches this and talks to it over stdio
```

| What | Where |
|---|---|
| API and OpenAPI docs | http://127.0.0.1:8000/docs |
| Kafka, from the host | localhost:59092 |
| PostgreSQL | 127.0.0.1:5435 |
| Prometheus | http://127.0.0.1:9095 |
| Qdrant | http://127.0.0.1:6333 |
| Ollama | http://127.0.0.1:11434 |

`FINSIGHT_DB`, `FINSIGHT_QDRANT`, `FINSIGHT_OLLAMA`, `FINSIGHT_LLM_MODEL` and `FINSIGHT_LLM_PRICE_PER_1K_TOKENS` override
the defaults.

## Things that went wrong

- The first agent let the model choose every tool call. It guessed a customer id and made up feature values instead of
  reading them, so the pipeline now gathers the case file before the model gets a turn.
- The agent listed each citable source once per passage instead of once per source.
- The first explanation evaluation exposed two bugs in the evaluation harness itself. They were fixed before the results
  above were produced.
- Connections to PostgreSQL waited 130 s when addressed as `localhost`; the services use 127.0.0.1.

## Not built

- An analyst console. The API and its OpenAPI docs are the interface.
- Sign-in. A review records the reviewer's name without proving it.
- Cloud deployment. Amazon Bedrock and AgentCore were planned as optional extras and were not built; everything runs
  locally and nothing calls a paid service.

## Design decisions

- [ADR-0001](docs/adr/ADR-0001-python-fastapi.md): Python and FastAPI for the ML and agent services, unlike the Java used
  in the rest of the portfolio
- [ADR-0002](docs/adr/ADR-0002-testing-deferred.md): automated tests deferred; verification by running
- [ADR-0003](docs/adr/ADR-0003-ollama-default-llm.md): Ollama as the default language model, with hosted providers
  strictly optional

## Testing

There are no unit tests yet (see ADR-0002). The evaluations run over fixed question and case sets, and their results are
committed under `evaluation/`.

## Project layout

```
finsight-ai/
├── services/
│   ├── ml/          data generator, training, model comparison
│   ├── api/         FastAPI: scoring, cases, evidence, explanations, investigations, reviews
│   ├── stream/      Kafka producer and scorer
│   ├── cases/       case opener and feedback export
│   ├── knowledge/   ingestion, indexing, retrieval, evaluations
│   ├── llm/         Ollama client
│   └── agent/       LangGraph agent, tools, MCP server, guardrails
├── knowledge/       synthetic policies, runbooks and a forwarded message
├── evaluation/      question and case sets, results, comparisons
├── infra/           database schema, Prometheus config
└── compose.yaml
```

## Skills

- Machine learning with scikit-learn: synthetic data, feature engineering, imbalanced classification, evaluation with
  PR-AUC, model comparison
- Model serving with FastAPI, and streaming inference over Kafka with at-least-once delivery and idempotent consumers
- Retrieval-augmented generation: chunking with citations, local embeddings, vector search in Qdrant, similarity floors,
  refusing without evidence
- Local language models with Ollama
- Agents with LangGraph, tool calling and the Model Context Protocol
- AI safety: prompt-injection screening, PII redaction, output validation
- GenAI evaluation: retrieval metrics (top-k, MRR), citation coverage, LLM-as-judge faithfulness, prompt comparison
- Human-in-the-loop review and feedback datasets
- Telemetry for model calls with Prometheus: tokens, latency and cost
- Python 3.12, PostgreSQL and Docker Compose
