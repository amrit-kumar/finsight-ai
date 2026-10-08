"""
Opens an investigation case for every declined transaction, and for every approval scoring at or above the review
threshold (AI-07).

    python -m services.cases.opener --threshold 40

Reads `transactions.scored` and writes to Postgres. A case carries the score and the reasons behind it, so an analyst
starts from why the case exists rather than from a bare number. A decline always opens one: the model's decision and
the case threshold are separate settings, and a threshold set above the decline point must not leave declines unseen.
The threshold, a score from 0 to 100, widens the net to approvals that came close; its default sits below where the
deployed model declines.
"""

import argparse
import json
import os
import sys
import time

import psycopg
from confluent_kafka import Consumer, KafkaError

SCORED = "transactions.scored"


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--bootstrap", default="localhost:59092")
    # The default is the compose database's synthetic local login; anywhere else, FINSIGHT_DB says where to connect.
    # 127.0.0.1 rather than localhost, which resolves to ::1 first and costs a connect timeout (see services/api/main.py).
    parser.add_argument("--database",
                        default=os.environ.get("FINSIGHT_DB", "postgresql://finsight:finsight@127.0.0.1:5435/finsight"))
    parser.add_argument("--threshold", type=int, default=40,
                        help="approvals scoring at or above this open a case too; declines always do")
    parser.add_argument("--exit-when-idle", type=float, default=0,
                        help="seconds without an outcome before stopping with a summary; 0 runs until Ctrl+C")
    args = parser.parse_args()

    consumer = Consumer({"bootstrap.servers": args.bootstrap, "group.id": "finsight-case-opener",
                         "enable.auto.commit": False, "auto.offset.reset": "earliest"})
    last_outcome = None

    def assigned(_consumer, _partitions):
        nonlocal last_outcome
        last_outcome = time.monotonic()  # idle time counts from assignment, as in the scorer

    consumer.subscribe([SCORED], on_assign=assigned)

    opened = already_open = below = unreadable = 0
    with psycopg.connect(args.database, autocommit=True) as db:
        try:
            while not args.exit_when_idle or last_outcome is None or time.monotonic() - last_outcome < args.exit_when_idle:
                message = consumer.poll(1.0)
                if message is None:
                    continue
                if message.error():
                    if message.error().code() != KafkaError.UNKNOWN_TOPIC_OR_PART:
                        print(f"consumer error: {message.error()}", file=sys.stderr)
                    continue

                last_outcome = time.monotonic()
                try:
                    outcome = json.loads(message.value())
                    if outcome["decision"] != "DECLINE" and outcome["score"] < args.threshold:
                        below += 1
                    else:
                        # Idempotent by transaction id: a replayed outcome finds its case already there and adds nothing.
                        inserted = db.execute(
                            "INSERT INTO cases (transaction_id, score, decision, reasons) VALUES (%s, %s, %s, %s)"
                            " ON CONFLICT (transaction_id) DO NOTHING",
                            (outcome["transaction_id"], outcome["score"], outcome["decision"],
                             json.dumps(outcome["reasons"]))).rowcount
                        opened += inserted
                        already_open += 1 - inserted
                except (ValueError, KeyError, TypeError) as bad:
                    # The topic is the scorer's own, so this means a bug upstream; say so and keep the queue moving.
                    unreadable += 1
                    print(f"unreadable outcome at offset {message.offset()}: {bad}", file=sys.stderr)

                # The row is written before the offset is committed. A crash in between replays the outcome, and the
                # unique transaction id turns that replay into a no-op.
                consumer.commit(message=message, asynchronous=False)
        except KeyboardInterrupt:
            pass
        finally:
            consumer.close()

    print(f"opened {opened} cases; {already_open} were already open; {below} approvals below the threshold of {args.threshold}; "
          f"{unreadable} unreadable")
    return 0


if __name__ == "__main__":
    sys.exit(main())
