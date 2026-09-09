"""
Generates a synthetic payment dataset with realistic fraud.

Synthetic on purpose and without exception - no real customer or financial data enters this
repository, ever. The generator is written so the fraud is *learnable but not trivial*: fraudulent
rows differ in distribution rather than by a single give-away column, because a model that scores
0.99 on a dataset with a leak teaches nothing except that the dataset had a leak.

    python services/ml/generate_data.py --rows 50000 --out data/transactions.csv
"""

import argparse
import pathlib

import numpy as np
import pandas as pd

# Roughly the rate seen in card payments. Deliberately imbalanced, because the imbalance is the
# whole difficulty: a model predicting "never fraud" scores 99.3% accuracy and is worthless.
FRAUD_RATE = 0.007


def generate(rows: int, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    fraud = rng.random(rows) < FRAUD_RATE

    # Legitimate amounts are log-normal, which is what real spend looks like: many small, few large.
    amount = np.where(
        fraud,
        rng.lognormal(mean=5.2, sigma=1.4, size=rows),   # fraud skews larger, with overlap
        rng.lognormal(mean=3.6, sigma=1.1, size=rows),
    )

    # Velocity: transactions by this customer in the last hour. Card testing shows up here.
    velocity = np.where(
        fraud,
        rng.poisson(lam=6.0, size=rows),
        rng.poisson(lam=1.2, size=rows),
    )

    # Distance from the customer's usual location, in km.
    geo_distance = np.where(
        fraud,
        rng.exponential(scale=420.0, size=rows),
        rng.exponential(scale=25.0, size=rows),
    )

    # How far this amount sits from the customer's own history, in their own standard deviations.
    amount_zscore = np.where(
        fraud,
        rng.normal(loc=2.1, scale=1.3, size=rows),
        rng.normal(loc=0.0, scale=1.0, size=rows),
    )

    account_age_days = np.where(
        fraud,
        rng.exponential(scale=45.0, size=rows),
        rng.exponential(scale=600.0, size=rows),
    )

    hour = np.where(
        fraud,
        rng.integers(0, 24, size=rows),          # fraud is flat across the clock
        rng.normal(loc=14, scale=4, size=rows).clip(0, 23).astype(int),
    )

    frame = pd.DataFrame({
        "amount_minor": (amount * 100).astype(int),
        "velocity_1h": velocity,
        "geo_distance_km": geo_distance.round(1),
        "amount_zscore": amount_zscore.round(3),
        "account_age_days": account_age_days.round(1),
        "hour_of_day": hour,
        "is_new_device": (rng.random(rows) < np.where(fraud, 0.55, 0.06)).astype(int),
        "is_fraud": fraud.astype(int),
    })
    return frame.sample(frac=1.0, random_state=seed).reset_index(drop=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--rows", type=int, default=50_000)
    parser.add_argument("--out", default="data/transactions.csv")
    args = parser.parse_args()

    frame = generate(args.rows)
    path = pathlib.Path(args.out)
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(path, index=False)

    fraud_count = int(frame.is_fraud.sum())
    print(f"wrote {len(frame):,} rows to {path}")
    print(f"  fraud: {fraud_count:,} ({fraud_count / len(frame):.2%})")


if __name__ == "__main__":
    main()
