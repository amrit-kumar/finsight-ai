"""
Compares fraud models on the same held-out rows (AI-22, the half that needs no language model).

    python -m services.ml.compare --data data/transactions.csv --out evaluation/model-comparison.json

Every candidate is trained on the same training rows and judged on the same test rows, with its threshold chosen by the
same rule as the deployed model's - so a difference in the table is a difference between models, not between ways of
measuring them. Single-row latency is measured as well, because the stream scores one transaction at a time.
"""

import argparse
import json
import pathlib
import statistics
import time

import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from services.ml.train import baseline, best_f1_threshold, split

CANDIDATES = {
    "random forest (deployed)": baseline,
    "gradient boosting (hist)": lambda: HistGradientBoostingClassifier(class_weight="balanced", random_state=42),
    # The linear floor: whatever the others add has to be worth more than this.
    "logistic regression": lambda: make_pipeline(StandardScaler(),
                                                 LogisticRegression(class_weight="balanced", max_iter=1000)),
}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="data/transactions.csv")
    parser.add_argument("--out", default="evaluation/model-comparison.json")
    args = parser.parse_args()

    x_train, x_test, y_train, y_test = split(pd.read_csv(args.data))
    results = []
    for name, build in CANDIDATES.items():
        model = build()
        started = time.perf_counter()
        model.fit(x_train, y_train)
        fit_seconds = time.perf_counter() - started

        probabilities = model.predict_proba(x_test)[:, 1]
        threshold, precision, recall = best_f1_threshold(y_test, probabilities)

        # One transaction at a time, the way the stream scores them: the median of 200 single-row predictions.
        single_row = []
        for i in range(200):
            row = x_test.iloc[[i]]
            started = time.perf_counter()
            model.predict_proba(row)
            single_row.append(time.perf_counter() - started)

        results.append({
            "model": name,
            "pr_auc": round(float(average_precision_score(y_test, probabilities)), 4),
            "roc_auc": round(float(roc_auc_score(y_test, probabilities)), 4),
            "threshold": round(threshold, 4),
            "precision": round(precision, 4),
            "recall": round(recall, 4),
            "fit_seconds": round(fit_seconds, 2),
            "single_row_ms": round(statistics.median(single_row) * 1000, 2),
        })

    report = {"rows_test": int(len(y_test)), "frauds_in_test": int(y_test.sum()), "models": results}
    path = pathlib.Path(args.out)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print(f"{len(y_test):,} test rows, {int(y_test.sum())} of them fraud; each threshold at that model's best F1")
    print(f"  {'model':<26} {'PR-AUC':>7} {'ROC-AUC':>8} {'precision':>9} {'recall':>7} {'fit s':>6} {'1-row ms':>9}")
    for r in results:
        print(f"  {r['model']:<26} {r['pr_auc']:>7} {r['roc_auc']:>8} {r['precision']:>9} {r['recall']:>7} "
              f"{r['fit_seconds']:>6} {r['single_row_ms']:>9}")
    print(f"\nreport -> {path}")


if __name__ == "__main__":
    main()
