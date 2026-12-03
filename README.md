# FinSight AI

Intelligent financial risk and investigation platform — ML risk scoring, RAG-grounded evidence and a
tool-calling agent that produces an explanation a fraud analyst can act on.

Not a chatbot.

> **Status: 20 of 22 features working** (AI-01 … AI-19, AI-22). Model trained and served — see
> [Model results](#model-results), including what the numbers do **not** mean.

---

## Problem

A fraud model outputs `risk = 0.87`. That number, alone, tells an analyst nothing they can act on:

- **Why** is this transaction suspicious? Which signals drove the score?
- **What policy applies** to this merchant category, amount band and jurisdiction?
- **What historical behaviour** of this customer is relevant — is this normal for them?
- **What similar cases** were investigated before, and how were they resolved?
- **What should happen next** — release, hold, escalate, request documents?

Analysts answer these by hand today, opening five systems per case. The gap is not model accuracy; it
is that the evidence needed to justify a decision is scattered and unlinked.

## Purpose

Combine a classical ML risk score with retrieved evidence and an agent that can look things up:

```
ML risk score + transaction history + RAG knowledge
    + fraud policies + GenAI agent + human review
        → explainable investigation workflow
```

Every generated explanation is **grounded in retrieved evidence** and evaluated for faithfulness. A
human approves, rejects or escalates, and that decision feeds back into evaluation. The agent never
decides alone.

## Skills demonstrated

Classical ML (feature engineering, training, honest evaluation) · FastAPI model serving · streaming
scoring over Kafka · embeddings and vector search · RAG pipelines · LangGraph agents · tool calling ·
MCP · AI guardrails (prompt injection, PII) · GenAI evaluation · human-in-the-loop workflows · cost
and latency telemetry · optional Amazon Bedrock and AgentCore.

---

## Architecture

```mermaid
flowchart TB
    Stream[Transaction stream<br/>Kafka] --> Feat[Feature pipeline<br/>velocity · geo deviation · amount · device]
    Feat --> Model[Fraud model<br/>scikit-learn / XGBoost]
    Model --> Score[Risk score]
    Score --> Cases{Above threshold?}
    Cases -->|yes| Case[Investigation case created]

    subgraph evidence["Evidence layer"]
        Tx[(Transactions)]
        Pol[(Fraud policies)]
        Hist[(Customer history)]
        Prior[(Prior cases)]
    end

    Case --> RAG[RAG retrieval<br/>Qdrant vector search]
    evidence --> RAG
    RAG --> Agent[LangGraph agent<br/>tool calling]
    Agent -->|tools| Tools[transaction lookup · customer lookup · risk lookup · policy search]
    Tools --> evidence
    Agent --> Guard[Guardrails<br/>injection · PII · unsafe output]
    Guard --> Expl[Analyst explanation<br/>+ recommended action]
    Expl --> Human[Human review<br/>approve / reject / escalate]
    Human --> Eval[(Feedback + evaluation store)]

    Agent -.-> LLM{{LLMProvider}}
    LLM --> Ollama[OllamaProvider — DEFAULT]
    LLM -.optional.-> Bedrock[BedrockProvider]
```

**The provider boundary is the point.** `LLM_PROVIDER=ollama` must be enough to run the complete demo
offline. Bedrock and AgentCore are optional evidence of cloud capability, never a prerequisite — and
never something that runs up a bill by accident.

---

## Technology & rationale

| Technology | Why it is here |
|---|---|
| Python 3.12 | The correct language for the ML and agent work; the deliberate exception to the portfolio's Java baseline |
| FastAPI + Pydantic | Typed request/response contracts and generated OpenAPI for the inference and agent endpoints |
| scikit-learn (XGBoost optional) | Well-understood baselines; the point is honest evaluation, not exotic models |
| pandas | Feature engineering over synthetic transaction history |
| Kafka 4.2 | The transaction stream the scorer consumes (AI-06), fed by a synthetic producer; FinCore reaches the model over `/score` |
| PostgreSQL | Cases, decisions, feedback, evaluation runs |
| Qdrant 1.19 | Vector search for policies and prior cases — replaces Pinecone, Apache-2.0, runs locally |
| Ollama | Local LLM inference — replaces Bedrock for the default path, MIT-licensed |
| LangGraph | Explicit agent graph with inspectable state, rather than an opaque loop |
| MCP Python SDK | Exposes the investigation tools over MCP so other clients can call them |
| Amazon Bedrock | **Optional** provider — consumption-priced, never required |
| Amazon AgentCore | **Optional** agent runtime experiment — never required |

**Cost guard:** Bedrock and AgentCore are consumption-priced. No code path reaches them unless
`LLM_PROVIDER=bedrock` is set explicitly. There is no default that spends money.

---

## Feature matrix

| ID | Feature | Status | Evidence |
|---|---|---|---|
| AI-01 | Synthetic dataset | ✅ done | 50,000 rows, 0.77% fraud |
| AI-02 | Feature engineering | ✅ done | velocity, geo, z-score, device |
| AI-03 | Fraud ML baseline | ✅ done | RandomForest, class-weight balanced |
| AI-04 | Model evaluation | ✅ done | **PR-AUC 0.979, recall 0.938** |
| AI-05 | Model serving | ✅ done | FastAPI `/score` on :8000 |
| AI-06 | Streaming scoring — consume transactions, score in flight | ✅ done | **2,000 of 2,000 scored across a hard-killed scorer: none lost, 1 replayed; 2 malformed events rejected** |
| AI-07 | Investigation cases — auto-create above threshold | ✅ done | **every decline and near miss (13 of 2,000) opened exactly one case; a full replay opened none twice; served by `/cases`** |
| AI-08 | Knowledge ingestion — policies, runbooks, documents | ✅ done | **8 synthetic documents chunked by section with citation ids; a phone number redacted and an injected message quarantined on the way in; ingesting again gives identical chunks** |
| AI-09 | Embeddings + vector search — semantic retrieval | ✅ done | **25 chunks in Qdrant, embedded on this machine; the right source first for 11 of 12 test queries and in the top three for all 12, at a median of 18.9 ms a search** |
| AI-10 | RAG pipeline — retrieve evidence before generation | ✅ done | **explanations written by a local model from retrieved evidence only: of 7 real cases, 5 explained and 2 withheld by the output check; no evidence refused before the model is called; the passing explanations still make unsupported claims, which AI-17 measures** |
| AI-11 | Explain transaction | ✅ done | plain-language reasons |
| AI-12 | Investigation agent — searches transactions, history, policies | ✅ done | **a LangGraph agent on two real cases: the transaction, the customer and the policies for every reason gathered first, then a what-if score the model asked for on the real features; one report passed the output check, one was withheld even after a rewrite** |
| AI-13 | Tool calling — transaction / customer / risk lookup | ✅ done | **transaction, customer and risk lookups over every scored transaction, called with real and unknown ids; a what-if moved a 100 to a 19** |
| AI-14 | MCP integration — expose investigation tools | ✅ done | **an MCP client launched the server over stdio, listed its 3 tools and called each; a call missing its argument came back as a tool error** |
| AI-15 | Human review — approve / reject / escalate | ✅ done | **every decision recorded with who and why; moves off the allowed paths refused (409); two reviewers at once: one succeeds, one is refused** |
| AI-16 | Guardrails — prompt injection, PII, unsafe output | ✅ done | **rule-based, checked against planted inputs: injected documents refused, personal data redacted (Luhn and IBAN checked), unsafe or ungrounded output stopped; grounded text passes** |
| AI-17 | GenAI evaluation — faithfulness, relevancy, groundedness | ✅ done | **retrieval: the right document first for 26 of 30 fixed questions, evidence for none of 4 off-topic; explanations of 8 fixed cases: 1 refused as expected, 4 passed the output check and 3 were withheld for citing nothing, 14 of 15 reasons mentioned, 28 of 31 claims supported by a judge that is the same 3B model** |
| AI-18 | Feedback loop — analyst decisions captured for evaluation | ✅ done | **closed cases exported as labelled rows beside the model's score; a decline the analyst approved counts as a false alarm; open and escalated cases left out** |
| AI-19 | Cost / latency telemetry — tokens, model latency, request cost | ✅ done | **scoring time and counts from the API and the scorer, read back through Prometheus, its median within 1.3 ms of the scorer's exact one; tokens, time and cost for every language-model call, agreeing with the per-call figures** |
| AI-20 | AWS deployment — Bedrock, S3, OpenSearch, IAM, CloudWatch (optional) | ⏳ planned | |
| AI-21 | AgentCore deployment — agent runtime, identity, observability (optional) | ⏳ planned | |
| AI-22 | Model / version comparison — prompts, models, evaluations | ✅ done | **models: 3 on the same 12,500 rows, equal on quality, 0.94–40.8 ms per row; prompts: 2 on the same 8 explanation cases, the challenger ahead on every score but faithfulness and still not adopted, because its lines cite without explaining** |

Legend: ⏳ planned · 🚧 in progress · ✅ done

---

## Build plan

### M1 — Data & model (AI-01 … AI-05)

Synthetic transaction generator producing labelled fraud with realistic class imbalance — **synthetic
only, never real customer data**. Feature pipeline computing velocity (count and value over rolling
windows), location deviation from the customer's usual geography, amount deviation from their own
history, and device risk. A baseline classifier, evaluated with precision/recall/ROC-AUC/PR-AUC and a
confusion matrix — **numbers reported exactly as measured**, PR-AUC given priority because the classes
are imbalanced and accuracy would be misleading. FastAPI `/score` endpoint serving the persisted model.
*Verify*: generate the dataset, train, print the real metrics, POST a transaction and read the score.

### M2 — Streaming & cases (AI-06 … AI-07)

Kafka consumer scoring transactions as they arrive, published by a synthetic producer (FinCore reaches the model over
`/score`). Cases opened
automatically above a configurable threshold, with the score and contributing features attached so the
analyst sees why the case exists.

### M3 — Knowledge & RAG (AI-08 … AI-11)

Ingest fraud policies and runbooks, chunk and embed them into Qdrant. Retrieval returns evidence with
citations. The explanation endpoint generates a natural-language account of the score **from retrieved
evidence only** — if retrieval returns nothing relevant, it says so rather than inventing a rationale.

### M4 — Agent (AI-12 … AI-15)

LangGraph agent with explicit state and tool calls: transaction lookup, customer lookup, risk lookup,
policy search. Tools exposed over MCP so other clients can drive the same investigation. Human review
step — approve, reject or escalate — recorded with the analyst's reasoning.

### M5 — Safety & evaluation (AI-16 … AI-19)

Prompt-injection defences on every retrieved document (retrieved content is data, never instructions),
PII redaction before generation, unsafe-output filtering. Evaluation harness scoring faithfulness,
relevancy and groundedness on a fixed question set. Analyst feedback captured as evaluation labels.
Token, latency and cost telemetry per request.

### M6 — Optional cloud (AI-20 … AI-22)

Bedrock provider behind the existing `LLMProvider` interface, AgentCore runtime experiment, and a
comparison harness that runs the same evaluation set across prompts and models. All three gated behind
explicit configuration; the local path never touches them.

---

## Repository layout

```
finsight-ai/
├── services/
│   ├── ml/            feature pipeline, training, evaluation
│   ├── api/           FastAPI inference + case API
│   ├── stream/        Kafka scorer and synthetic transaction producer
│   ├── cases/         opens investigation cases from the scored stream
│   ├── knowledge/     chunks, embeds and searches the policies and runbooks
│   └── agent/         LangGraph agent, tools, MCP server
├── ui/                Angular 22 analyst investigation console
├── data/              synthetic datasets (generated, gitignored)
├── knowledge/         fraud policies, runbooks and forwarded documents (synthetic)
├── notebooks/         exploration
├── evaluation/        eval sets, results, comparison reports
├── compose.yaml       local infrastructure: Kafka, Postgres, Prometheus and Qdrant
├── infra/
│   ├── postgres/      the cases schema, run on the database's first start
│   └── prometheus/    scrape configuration for the API and the scorer
├── postman/           collection + local environment
├── docs/
│   ├── adr/  diagrams/
│   └── screenshots/   api · ui · architecture · ml · ai · security
├── scripts/
└── .github/workflows/
```

## Local setup

**Prerequisites** — Python 3.12 and Docker Desktop. The local model (Ollama) runs in Docker as well; the analyst console
(Node) is not built.

From the repository root, in a virtual environment (`.venv\Scripts\activate` on Windows, `source .venv/bin/activate`
elsewhere):

```bash
python -m venv .venv
```

```bash
python -m pip install -r requirements.txt
```

The data, the model and the scoring API (AI-01 … AI-05):

```bash
python services/ml/generate_data.py
```

```bash
python services/ml/train.py
```

```bash
python -m uvicorn services.api.main:app --port 8000
```

Streaming scoring (AI-06): Kafka from `compose.yaml`, then the scorer in one terminal and the producer in another.

```bash
docker compose up -d kafka
```

```bash
python -m services.stream.scorer
```

```bash
python -m services.stream.producer --count 2000
```

Outcomes go to `transactions.scored`, and anything that cannot be scored to `transactions.rejected` with the reason.
Delivery is at least once. Measured locally at a median of 41.8 ms of scoring time per event (p95 57.4 ms), with the scorer running alone. After a hard
kill, a replacement scorer got its partition back 40 seconds later - once the group gave up on the dead member - and
carried on from the last committed offset.

Cases (AI-07): Postgres from the same compose file - with a synthetic, local-only password, see `.env.example` - and the
case opener beside the scorer.

```bash
docker compose up -d postgres
```

```bash
python -m services.cases.opener
```

Every decline opens a case, and so does any approval scoring 40 or more (`--threshold`): a band below where the model
declines, so near misses reach a person too. Opening is idempotent by transaction id, so the scorer's replays never open a
second case. `GET /cases` lists the open cases, highest score first; `GET /cases/{id}` returns one.

Telemetry (AI-19): Prometheus from the same compose file scrapes the API's `/metrics` and the scorer, which serves its
metrics when started with `--metrics-port 9102`.

```bash
docker compose up -d prometheus
```

```bash
python -m services.stream.scorer --metrics-port 9102
```

`finsight_scoring_seconds` is the time to score one transaction and `finsight_scored_total` counts decisions, from
whichever process did the scoring. Measured locally with the API and the scorer scoring at the same time: a median of
106 ms a transaction, with Prometheus's histogram median within 1.3 ms of the scorer's exact figure.

For the language model, by model: `finsight_llm_tokens_total` (prompt and completion), `finsight_llm_seconds` and
`finsight_llm_cost_total`, with `finsight_explanations_total` counting explanations by outcome. Cost stays 0 for a local
model unless `FINSIGHT_LLM_PRICE_PER_1K_TOKENS` sets a hosted model's rate. Measured locally over 9 explanation calls on
the CPU: 4,226 prompt and 1,998 completion tokens, a mean of 29.7 s a call.

Review (AI-15): a person decides each case - approve (legitimate), reject (fraud confirmed) or escalate - and says why.

```bash
curl -X POST localhost:8000/cases/1/review -H "content-type: application/json" -d "{\"action\": \"ESCALATE\", \"reviewer\": \"analyst@example.local\", \"reason\": \"New device on an old account.\"}"
```

Approve and reject are allowed from OPEN or ESCALATED, escalate only from OPEN; anything else is refused with a 409. Every
decision is kept in `case_reviews`, and `GET /cases/{id}/reviews` returns a case's history. There is no sign-in yet, so
`reviewer` records a name rather than proving one.

Feedback (AI-18): closed cases exported as labelled evaluation data - the model's score and decision beside the analyst's
verdict, who gave it and why.

```bash
python -m services.cases.export_feedback
```

A rejected case is labelled fraud (1) and an approved one a false alarm (0); open and escalated cases have no verdict yet
and are left out. The file goes to `data/feedback.csv`, outside version control.

Investigation tools (AI-13): every scored transaction is kept, with its customer - one of 150 synthetic ones by default
(`--customers` on the producer) - so an investigation has something to look up. The tools are plain functions in
`services/agent/tools.py`:

```bash
python -c "from services.agent import tools; print(tools.customer_lookup('cust-0037', recent=3))"
```

`transaction_lookup` returns a transaction with its features, outcome and case; `customer_lookup` a customer's history;
`risk_lookup` the deployed model's view of any features, for asking what would change an outcome. A lookup that finds
nothing answers `"found": false`.

Over MCP (AI-14): the same tools for any MCP client - an agent, an IDE, the MCP Inspector. The client launches the server as
a subprocess and talks to it over stdio:

```bash
python -m services.agent.mcp_server
```

Guardrails (AI-16): rule-based checks in `services/agent/guardrails.py` for text passing to and from a language model.
`redact` takes out emails, card numbers, IBANs and international phone numbers; `screen_document` refuses a retrieved
document that reads as instructions to the model; `check_output` stops an explanation that leaks personal data or a
credential, recommends anything beyond release, hold, escalate or request documents, or cites evidence it was not given.

```bash
python -c "from services.agent.guardrails import redact; print(redact('Paid from DE89 3704 0044 0532 0130 00, contact +44 20 7946 0958'))"
```

Knowledge (AI-08): the policies and runbooks an investigation cites, in `knowledge/`, split into chunks by section. Each
chunk keeps its citation id (`policy-velocity`), title and section; personal data is redacted on the way in, and a chunk
that reads as instructions to a model is quarantined instead of kept.

```bash
python -m services.knowledge.ingest
```

Chunks go to `data/knowledge-chunks.jsonl`, and anything held back to `data/knowledge-quarantine.jsonl` with the rules it
matched.

Vector search (AI-09): Qdrant from the same compose file, and the chunks embedded on this machine by
`BAAI/bge-small-en-v1.5` through fastembed - a quantised ONNX model of about 64 MB, downloaded to fastembed's cache on
first use.

```bash
docker compose up -d qdrant
```

```bash
python -m services.knowledge.index
```

```bash
python -m services.knowledge.index --search "6 transactions in the last hour" --kind policy
```

Building again from the same chunks changes nothing, and a chunk no longer among them leaves the index. `--kind` keeps a
search to policies, runbooks or forwarded messages. Measured locally on 12 queries - seven reworded questions and the
scoring API's five kinds of reason: the right source first for 11 and in the top three for all 12, at a median of 18.9 ms
a search, embedding the query included.

Evidence before generation (AI-10): for a case, the policy and runbook passages its reasons rest on - above a similarity
floor of 0.6, two a reason at most - and the prompt a model will be given, with the evidence screened again for
instructions and personal data redacted. A reason no passage speaks to is listed as unexplained, and a case with no
evidence at all gets a refusal instead of a prompt. Only this endpoint needs Qdrant.

```bash
curl 127.0.0.1:8000/cases/1/evidence
```

Measured locally on 7 cases, with the embedding model loaded: a median of 102 ms for a case's evidence.

The explanation itself comes from a local model (ADR-0003): Ollama from the same compose file, and `qwen2.5:3b` (1.9 GB,
pulled once into a named volume that `docker compose down` keeps).

```bash
docker compose up -d ollama
```

```bash
docker compose exec ollama ollama pull qwen2.5:3b
```

```bash
curl -X POST 127.0.0.1:8000/cases/1/explanation
```

The model writes from the retrieved evidence alone. Its draft passes AI-16's output check before it is returned, or is
withheld with the problems found, and a case with no evidence is refused without calling the model. Measured locally on
the CPU - Docker could not reach this machine's GPU - on 7 real cases: 5 explained and 2 withheld (both citing nothing,
one also recommending an action outside the four), a median of 30.8 s an explanation. Two repeat calls for one case gave
the same text as each other, though not the first call's. The explanations that pass still make claims the evidence does not support - one calls 6 transactions
"above the threshold of 8" - and that is what AI-17's evaluation measures.

The investigation agent (AI-12): a LangGraph state machine for one case. The pipeline gathers the case file - the
transaction, the customer's history and the policies for each reason - and the model asks for anything more, one tool at
a time, then writes a cited report with one recommendation. The report passes the output check or is withheld, after one
chance to fix what the check found; the analyst still decides, with `POST /cases/{id}/review`.

```bash
python -m services.agent.investigate 1
```

```bash
curl -X POST 127.0.0.1:8000/cases/1/investigation
```

Every tool call comes back with who asked for it, the pipeline or the model. A first version that let the model drive
every tool guessed a customer id and a set of features instead of reading them, which is why the pipeline gathers them.
Measured locally on the CPU on two real cases: 181.7 s and 189.4 s in the model; one report passed the output check, and
the other still cited nothing after its rewrite.

Retrieval evaluation (AI-17): a fixed set of 34 questions - 30 the knowledge answers, each with the document that answers
it, and 4 it does not - run against the index, with the results written to `evaluation/retrieval-results.json`.

```bash
python -m services.knowledge.evaluate
```

Measured locally: the right document first for 26 of 30 questions and in the top three for 29, mean reciprocal rank
0.919. Every answerable question got evidence above the floor and no unanswerable one did; 46 of the 58 passages kept
came from a right document.

The explanations themselves are scored on 8 fixed cases in `evaluation/explanation-cases.json`, with the results in
`evaluation/explanation-results.json`: citations counted per paragraph or list item, coverage by rule - does the
explanation mention each reason - and faithfulness by a model judging each claim against the reasons and the evidence.

```bash
python -m services.knowledge.evaluate_explanations
```

Measured locally on the CPU, `qwen2.5:3b` explaining and judging: the case with no evidence refused; of the other 7, 4
explanations passed the output check and 3 were withheld for citing nothing; 5 of 24 paragraphs and list items carry a
citation; 14 of 15 reasons mentioned; 28 of 31 claims supported; a median of 21.0 s an explanation. The judge is the
same small model, so its verdicts sit claim by claim in the results file to be checked. An earlier run also explained 4
and withheld 3, but not the same 3.

| Surface | Address |
|---|---|
| Scoring API | http://localhost:8000 |
| OpenAPI | http://localhost:8000/docs |
| Kafka, for clients on the host | localhost:59092 |
| Postgres, this machine only | 127.0.0.1:5435 |
| Case queue | http://localhost:8000/cases |
| Prometheus | http://localhost:9095 |
| Qdrant, this machine only | http://127.0.0.1:6333 |
| Ollama, this machine only | http://127.0.0.1:11434 |

## Demo credentials

**Synthetic only.**

```
analyst@example.local
reviewer@example.local
```

All transaction and customer data is generated. No real financial data enters this repository, ever.

## API documentation & Postman

FastAPI generates OpenAPI at `/docs`. A Postman collection is planned, organised by capability:

```
FinSight AI
├── 00 - Health          ├── 03 - Cases         ├── 06 - Review
├── 01 - Scoring         ├── 04 - Knowledge     └── 99 - End-to-End Demo
├── 02 - Explanation     ├── 05 - Agent
```

## Verification approach

**Automated tests are deferred** — see `docs/adr/ADR-0002-testing-deferred.md`. Verification is
running it: generate data, train, read the printed metrics, POST a transaction, watch a case open,
read the grounded explanation with its citations.

**Two things are never fabricated**: model metrics and evaluation results. Every number in this README
is copied from an actual run, or it is not written down.

## Model results

Measured on 12,500 held-out rows, stratified split, threshold chosen from the precision-recall curve:

| Metric | Value |
|---|---|
| **PR-AUC** | **0.9794** — read this one |
| ROC-AUC | 0.9996 |
| Precision / Recall | 0.978 / 0.938 |
| Caught | **90 of 96 frauds**, 2 false alarms out of 12,404 legitimate |

Top features: `geo_distance_km` 0.30, `velocity_1h` 0.28, `account_age_days` 0.20.

> **What these numbers do not mean.** They say the *synthetic generator* separates its classes
> cleanly — not that fraud detection is easy. Real fraud data is far messier, adversarial, and shifts
> under you; PR-AUC near 0.98 on production data would be extraordinary and would more likely mean a
> leak. The pipeline, the evaluation discipline and the serving contract are the real output here.
> The score is a property of the dataset.

**Accuracy is deliberately not the headline.** At a 0.7% fraud rate, predicting "never fraud" scores
99.3% and catches nothing.

**Compared on the same rows (AI-22).** Two challengers, trained on the same training rows and judged on the same 12,500,
each with its threshold at its own best F1 (`python -m services.ml.compare`, report in `evaluation/model-comparison.json`):

| Model | PR-AUC | ROC-AUC | Precision | Recall | Fit | One row |
|---|---|---|---|---|---|---|
| Random forest (deployed) | 0.9794 | 0.9996 | 0.978 | 0.938 | 0.92 s | 40.8 ms |
| Gradient boosting (histogram) | 0.9718 | 0.9995 | 0.968 | 0.938 | 0.83 s | 5.1 ms |
| Logistic regression | 0.9784 | 0.9994 | 0.989 | 0.948 | 0.26 s | 0.94 ms |

Measured locally. With 96 frauds in the test rows, the quality differences come to one or two transactions - noise - so
the real finding is latency: the forest spends 40.8 ms on one row, most of what the stream spends per event. The deployed
model stays as it is, and each threshold is picked on the test rows, which flatters every model alike.

**Prompts compared on the same cases (AI-22).** AI-17's 8 explanation cases, explained by `qwen2.5:3b` with each prompt
and scored the same way, one judge for both (`python -m services.knowledge.compare_prompts`, report in
`evaluation/prompt-comparison.json`):

| Prompt | Passed the output check | Pieces cited | Reasons mentioned | Claims supported (judged) | Median per explanation |
|---|---|---|---|---|---|
| Cited prose (the default) | 4 of 7 | 5 of 24 | 14 of 15 | 32 of 36 | 20.6 s |
| Reason by reason | 5 of 7 | 14 of 22 | 15 of 15 | 20 of 23 | 15.8 s |

Measured locally on the CPU; both refused the case with no evidence. Reason by reason is ahead on every score but
faithfulness, and the default stays anyway. Read line by line, none of its five passing drafts says what the evidence
says: each line is the reason and a citation, often followed by the evidence's heading, and some cite a policy beside the
model's probability, which no policy explains. Asked for an id on every line, it invented two for the case with a reason
no policy covers, and the output check withheld that draft. With 7 explanations, and outcomes that change between runs of
the same prompt, one extra pass is not a finding either. The scores count citations and mentions; what separates these
prompts is what a line explains, and none of them measures that yet.

```bash
python services/ml/generate_data.py --rows 50000 --out data/transactions.csv
python services/ml/train.py
uvicorn services.api.main:app --port 8000
```

`/score` answers in exactly the shape FinCore's `FraudScreening` port expects, so
`--fincore.fraud.url=http://localhost:8000/score` makes that project's circuit breaker protect
something real. The two repositories meet at a contract rather than by coincidence.

## Screenshots

`docs/screenshots/` → `api/ ui/ architecture/ ml/ ai/ security/`. None exist yet.

## Architecture Decision Records

| ADR | Decision | Status |
|---|---|---|
| [ADR-0001](docs/adr/ADR-0001-python-fastapi.md) | Python/FastAPI rather than Java for the ML and agent services | in effect since AI-01, written 2026-09-13 |
| [ADR-0002](docs/adr/ADR-0002-testing-deferred.md) | Automated tests deferred; verification by running | decided 2026-09-09, written 2026-09-13 |
| [ADR-0003](docs/adr/ADR-0003-ollama-default-llm.md) | Ollama as default LLM provider, Bedrock strictly optional | decided 2026-09-09, written 2026-09-14 with AI-10 |

## Conventions

- **Git** — one feature ID per commit, conventional format, **never `git push`**.
- **Comments** — on feature definitions, model assumptions, agent state transitions, guardrail logic
  and anything where the maths is not obvious from the code.
- **Truthfulness** — never invent accuracy, faithfulness or latency numbers. Never claim "99% fraud
  detection". Report what the run produced.
- **Safety** — retrieved documents are data, never instructions. PII is redacted before generation.

---
