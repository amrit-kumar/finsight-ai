"""
Publishes synthetic transactions to `transactions` (AI-06), drawn from the generator the model was trained on but with a
different seed - so the stream looks like what the model learned from without replaying its training rows.

    python -m services.stream.producer --count 2000 --bootstrap localhost:59092

The fraud label never goes on the topic: a scorer that could read it would be marking its own homework. It goes to a
local file instead (`--truth`), so a run can be checked against it.
"""

import argparse
import csv
import json
import pathlib
import random
import sys
import uuid

from confluent_kafka import Producer

from services.ml.generate_data import generate


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--count", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--customers", type=int, default=150, help="how many synthetic customers the transactions share")
    parser.add_argument("--bootstrap", default="localhost:59092")
    parser.add_argument("--truth", default="data/stream-truth.csv")
    args = parser.parse_args()

    frame = generate(args.count, seed=args.seed)
    labels = frame.pop("is_fraud")
    failures = []
    producer = Producer({"bootstrap.servers": args.bootstrap, "enable.idempotence": True})

    truth_path = pathlib.Path(args.truth)
    truth_path.parent.mkdir(parents=True, exist_ok=True)
    # Customers come from a seeded generator of their own, not the transaction generator's, so adding them (AI-13) left
    # every transaction - and everything measured on the stream - exactly as it was.
    customers = random.Random(args.seed)
    with truth_path.open("w", newline="", encoding="utf-8") as truth:
        writer = csv.writer(truth)
        writer.writerow(["transaction_id", "is_fraud"])
        for features, label in zip(frame.to_dict(orient="records"), labels):
            transaction_id = str(uuid.uuid4())
            customer_id = f"cust-{customers.randrange(args.customers):04d}"
            producer.produce("transactions", key=transaction_id,
                             value=json.dumps({"transaction_id": transaction_id, "customer_id": customer_id,
                                               "features": features}),
                             on_delivery=lambda error, _: failures.append(error) if error else None)
            writer.writerow([transaction_id, int(label)])
            producer.poll(0)
    producer.flush()

    if failures:
        print(f"{len(failures)} of {args.count} not delivered; first: {failures[0]}", file=sys.stderr)
        return 1
    print(f"published {args.count} transactions, {int(labels.sum())} of them fraudulent - which only {truth_path} knows")
    return 0


if __name__ == "__main__":
    sys.exit(main())
