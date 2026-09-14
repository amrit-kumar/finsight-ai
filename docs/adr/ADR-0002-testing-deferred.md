# ADR-0002: Automated tests deferred; verification by running

- Status: accepted
- Decided: 2026-09-09, for the whole portfolio; in effect since AI-01
- Written: 2026-09-13, after the fact

## Context

The portfolio specification asks for automated tests on every feature. The priority for now is working features, each
shown running. For the ML half the most important checks are not unit tests anyway: they are evaluation numbers, which
have to be read and judged, along with how they were produced.

## Decision

No unit, integration or end-to-end tests for now. Features are verified by running them: generate the data, train, read
the printed metrics, call the service with a transaction and read what comes back. Metrics are reported as measured on
the synthetic dataset, never as claims about real-world fraud detection.

## Consequences

Regressions are not caught automatically - including silent ones in feature engineering, where a change can move the
model's metrics without raising any error. Re-running training and comparing the printed metrics by hand is the check
until this is revisited.
