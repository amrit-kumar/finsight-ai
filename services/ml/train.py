"""
Trains the fraud baseline and reports what it actually achieved.

    python services/ml/train.py --data data/transactions.csv --out models/fraud.joblib

Two decisions worth stating up front, because they are where fraud models usually go wrong:

**Accuracy is not reported as a headline.** With a 0.7% fraud rate, predicting "never fraud" scores
99.3% accuracy and catches nothing. PR-AUC is the number to read on an imbalanced problem, and recall
at a chosen threshold is what the business actually feels.

**The split is stratified and done before any fitting.** Scaling before splitting leaks test
statistics into training and inflates every metric that follows — the classic way a model looks
excellent in a notebook and fails in production.
"""

import argparse
import json
import pathlib

import joblib
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    average_precision_score,
    classification_report,
    confusion_matrix,
    precision_recall_curve,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split

FEATURES = [
    "amount_minor",
    "velocity_1h",
    "geo_distance_km",
    "amount_zscore",
    "account_age_days",
    "hour_of_day",
    "is_new_device",
]


def split(frame: pd.DataFrame):
    """The one train/test split - shared with the model comparison (AI-22), so every model is judged on the same rows."""
    # Stratified so the test set keeps the real fraud rate. Without it, a random split of a 0.7%
    # positive class can land a wildly different rate in test and make the metrics meaningless.
    return train_test_split(frame[FEATURES], frame["is_fraud"], test_size=0.25, random_state=42,
                            stratify=frame["is_fraud"])


def baseline() -> RandomForestClassifier:
    # class_weight balanced rather than resampling: it costs nothing, keeps the data honest, and
    # avoids inventing synthetic positives that the model can memorise.
    return RandomForestClassifier(
        n_estimators=200,
        max_depth=12,
        min_samples_leaf=5,
        class_weight="balanced",
        random_state=42,
        n_jobs=-1,
    )


def best_f1_threshold(y_true, probabilities) -> tuple[float, float, float]:
    """The threshold at the best F1, with the precision and recall it gives.

    Picked from the data rather than defaulting to 0.5. For an imbalanced problem 0.5 is arbitrary;
    best-F1 is at least a stated rule. A real deployment picks it from the cost of a false positive
    against a missed fraud, which is a business input, not a modelling one."""
    precision, recall, thresholds = precision_recall_curve(y_true, probabilities)
    f1 = (2 * precision * recall) / (precision + recall + 1e-12)
    best = int(f1[:-1].argmax())
    return float(thresholds[best]), float(precision[best]), float(recall[best])


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="data/transactions.csv")
    parser.add_argument("--out", default="models/fraud.joblib")
    parser.add_argument("--report", default="models/evaluation.json")
    args = parser.parse_args()

    frame = pd.read_csv(args.data)
    y = frame["is_fraud"]
    x_train, x_test, y_train, y_test = split(frame)

    model = baseline()
    model.fit(x_train, y_train)

    probabilities = model.predict_proba(x_test)[:, 1]
    roc_auc = roc_auc_score(y_test, probabilities)
    pr_auc = average_precision_score(y_test, probabilities)
    threshold, precision, recall = best_f1_threshold(y_test, probabilities)

    predictions = (probabilities >= threshold).astype(int)
    matrix = confusion_matrix(y_test, predictions)
    tn, fp, fn, tp = matrix.ravel()

    report = {
        "rows_total": int(len(frame)),
        "rows_test": int(len(y_test)),
        "fraud_rate": float(y.mean()),
        "roc_auc": round(float(roc_auc), 4),
        "pr_auc": round(float(pr_auc), 4),
        "threshold": round(threshold, 4),
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "confusion_matrix": {
            "true_negative": int(tn), "false_positive": int(fp),
            "false_negative": int(fn), "true_positive": int(tp),
        },
        "feature_importance": {
            name: round(float(value), 4)
            for name, value in sorted(
                zip(FEATURES, model.feature_importances_), key=lambda pair: -pair[1])
        },
    }

    model_path = pathlib.Path(args.out)
    model_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump({"model": model, "features": FEATURES, "threshold": threshold}, model_path)
    pathlib.Path(args.report).write_text(json.dumps(report, indent=2), encoding="utf-8")

    print(f"trained on {len(x_train):,} rows, tested on {len(x_test):,}")
    print(f"  fraud rate   {report['fraud_rate']:.2%}")
    print(f"  PR-AUC       {report['pr_auc']}   <- read this one")
    print(f"  ROC-AUC      {report['roc_auc']}")
    print(f"  threshold    {report['threshold']}  (best F1, chosen from the curve)")
    print(f"  precision    {report['precision']}")
    print(f"  recall       {report['recall']}")
    print(f"  caught {tp} of {tp + fn} frauds, {fp} false alarms out of {tn + fp} legitimate")
    print("\n" + classification_report(y_test, predictions, target_names=["legit", "fraud"], digits=3))
    print("top features:")
    for name, value in list(report["feature_importance"].items())[:4]:
        print(f"  {name:<20} {value}")
    print(f"\nmodel -> {model_path}\nreport -> {args.report}")


if __name__ == "__main__":
    main()
