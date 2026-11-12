# ADR-0003: Ollama as the default language model, Bedrock strictly optional

- Status: accepted
- Decided: in the 2026-09-09 build plan
- Written: 2026-09-14, with AI-10's generation

## Context

Explanations (AI-10) and the investigation agent (AI-12) need a language model. The portfolio is local-first: every core
demo runs on one PC with no cloud account and no paid SaaS. The prompts carry case evidence - redacted, but still about
customers - and a hosted model means sending them off the machine. Amazon Bedrock is the obvious hosted choice for a bank
already on AWS.

## Decision

Ollama is the model runtime, in Docker beside the rest of the stack (`compose.yaml`), and `qwen2.5:3b` is the default
model: 1.8 GB, small enough to run on a laptop's CPU. FinSight reaches
it through `services/llm/ollama.py`, one function over Ollama's chat API using the standard library - no SDK. The model is
a setting, `FINSIGHT_LLM_MODEL`. Bedrock stays optional (AI-20): if it is added, it comes as a second implementation with
the same function's shape, chosen by configuration, and the local path never touches it.

## Consequences

- Nothing leaves the machine, and a call costs no money: `finsight_llm_cost_total` stays at 0 unless a price per 1,000
  tokens is set, to see what a hosted model would charge for the same calls.
- A small local model caps quality. Explanations pass AI-16's output check before anyone reads them, and are evaluated
  (AI-17), because a 3B model makes mistakes a larger one would not.
- Gigabytes to download once - the 3.45 GB image and the model - kept in a named volume across `docker compose down`.
- It runs on the CPU. This machine has a GTX 1660 Ti, but Docker could not reach it (`nvidia-container-cli:
  initialization error: WSL environment detected but no adapters were found`), and fixing that means changing drivers or
  WSL rather than this project. Every latency measured here is CPU time.
- Temperature 0 and a fixed seed make explanations close to repeatable, not identical: two repeat calls for a case matched
  each other but not the first call. Evaluation explains each case once, in a fixed order, and keeps the drafts it scored.
