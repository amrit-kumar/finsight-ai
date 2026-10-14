"""
Scores transactions as they arrive (AI-06).

    python -m services.stream.scorer --bootstrap localhost:59092

Consumes `transactions`, scores each event with the same model and the same code as `POST /score`, and publishes the
outcome to `transactions.scored`, keyed by transaction id. An event that cannot be scored goes to `transactions.rejected`
with the reason, instead of stopping the stream behind it.

Delivery is at least once: an offset is committed only after the broker has confirmed the outcome, so a crash replays
the last events rather than losing them - and whatever reads the outcomes keys on the transaction id.
"""

import argparse
import json
import statistics
import sys
import time

from confluent_kafka import Consumer, KafkaError, Producer
from fastapi import HTTPException
from prometheus_client import start_http_server

from services.api.main import ScoreRequest, model_bundle, score

SOURCE, SCORED, REJECTED = "transactions", "transactions.scored", "transactions.rejected"


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--bootstrap", default="localhost:59092")
    parser.add_argument("--group", default="finsight-scorer")
    parser.add_argument("--exit-when-idle", type=float, default=0,
                        help="seconds without an event before stopping with a summary; 0 runs until Ctrl+C")
    parser.add_argument("--metrics-port", type=int, default=0, help="serve Prometheus metrics on this port; 0 serves none")
    args = parser.parse_args()

    try:
        model_bundle()  # a missing model should stop the scorer at start, not at its first event
    except HTTPException as missing:
        print(missing.detail, file=sys.stderr)
        return 1

    if args.metrics_port:
        # The model's metrics are recorded inside score(), shared with the API (AI-19); this is the scorer's door to them.
        start_http_server(args.metrics_port)

    consumer = Consumer({"bootstrap.servers": args.bootstrap, "group.id": args.group,
                         "enable.auto.commit": False, "auto.offset.reset": "earliest"})
    producer = Producer({"bootstrap.servers": args.bootstrap, "enable.idempotence": True})

    # Idle time counts from the moment partitions are assigned. After a crash the group keeps the dead member until its
    # session times out (45 seconds by default), and a replacement waiting out that rebalance is not idle.
    started, last_event = time.monotonic(), None

    def assigned(_consumer, partitions):
        nonlocal last_event
        last_event = time.monotonic()
        print(f"assigned {len(partitions)} partition(s) {last_event - started:.0f}s after starting", file=sys.stderr)

    consumer.subscribe([SOURCE], on_assign=assigned)

    failures = []
    timings, rejected = [], 0
    try:
        while not args.exit_when_idle or last_event is None or time.monotonic() - last_event < args.exit_when_idle:
            message = consumer.poll(1.0)
            if message is None:
                continue
            if message.error():
                # A topic that does not exist yet is normal on a fresh broker; any other error is worth seeing.
                if message.error().code() != KafkaError.UNKNOWN_TOPIC_OR_PART:
                    print(f"consumer error: {message.error()}", file=sys.stderr)
                continue

            last_event = time.monotonic()
            try:
                event = json.loads(message.value())
                started = time.perf_counter()
                outcome = score(ScoreRequest(**event["features"]))
                timings.append(time.perf_counter() - started)
                # The outcome carries its transaction, so whatever keeps the evidence (AI-13) never has to read the
                # source topic a second time.
                topic, value = SCORED, {"transaction_id": event["transaction_id"],
                                        "customer_id": event.get("customer_id"), "features": event["features"],
                                        **outcome.model_dump()}
            except (ValueError, KeyError, TypeError) as bad:  # malformed JSON and failed validation are ValueErrors
                rejected += 1
                topic, value = REJECTED, {"error": str(bad)[:500], "event": message.value().decode("utf-8", "replace")}

            producer.produce(topic, key=message.key(), value=json.dumps(value),
                             on_delivery=lambda error, _: failures.append(error) if error else None)
            # ponytail: flush and commit per event - at least once and easy to reason about; batch both for throughput.
            producer.flush()
            if failures:
                print(f"could not publish: {failures[0]} - stopping without committing, so the event is read again",
                      file=sys.stderr)
                return 1
            consumer.commit(message=message, asynchronous=False)
    except KeyboardInterrupt:
        pass
    finally:
        consumer.close()

    if timings:
        ordered = sorted(timings)
        p95 = ordered[int(0.95 * (len(ordered) - 1))]
        print(f"scored {len(ordered)}, rejected {rejected}; scoring time per event: "
              f"median {statistics.median(ordered) * 1000:.1f} ms, p95 {p95 * 1000:.1f} ms")
    else:
        print(f"scored 0, rejected {rejected}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
