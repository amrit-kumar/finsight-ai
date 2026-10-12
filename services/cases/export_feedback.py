"""
Exports analysts' decisions as labelled evaluation data (AI-18).

    python -m services.cases.export_feedback --out data/feedback.csv

One row per case a person has closed: the model's score and decision beside the analyst's verdict, who gave it and why.
A rejected case is fraud confirmed (label 1) and an approved case a false alarm (label 0). Open and escalated cases have
no verdict yet and are left out rather than guessed at. The file is what an evaluation or a retraining reads, so the
model is next judged against the decisions people actually made, not against its own predictions.
"""

import argparse
import csv
import os
import pathlib
import sys

import psycopg

# A closed case cannot move again, so its latest review is the one that closed it.
DECIDED = """
    SELECT c.transaction_id, c.score, c.decision AS model_decision,
           CASE last.to_status WHEN 'REJECTED' THEN 1 ELSE 0 END AS label,
           last.to_status AS verdict, last.reviewer, last.reason, last.reviewed_at
    FROM cases c
    JOIN LATERAL (
        SELECT to_status, reviewer, reason, reviewed_at
        FROM case_reviews
        WHERE case_id = c.id
        ORDER BY reviewed_at DESC, id DESC
        LIMIT 1
    ) last ON true
    WHERE c.status IN ('APPROVED', 'REJECTED')
    ORDER BY last.reviewed_at, c.id
"""


def main() -> int:
    parser = argparse.ArgumentParser()
    # 127.0.0.1 rather than localhost, which resolves to ::1 first and costs a connect timeout (see services/api/main.py).
    parser.add_argument("--database",
                        default=os.environ.get("FINSIGHT_DB", "postgresql://finsight:finsight@127.0.0.1:5435/finsight"))
    # Under data/, which is gitignored: this is a run's output, not something to version.
    parser.add_argument("--out", default="data/feedback.csv")
    args = parser.parse_args()

    with psycopg.connect(args.database) as db:
        cursor = db.execute(DECIDED)
        columns = [column.name for column in cursor.description]
        rows = cursor.fetchall()

    path = pathlib.Path(args.out)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(columns)
        writer.writerows(rows)

    confirmed = sum(1 for row in rows if row[3] == 1)
    declined_but_legitimate = sum(1 for row in rows if row[2] == "DECLINE" and row[3] == 0)
    print(f"exported {len(rows)} decided cases to {path}: {confirmed} fraud confirmed, {len(rows) - confirmed} false "
          f"alarms, {declined_but_legitimate} of them transactions the model had declined")
    return 0


if __name__ == "__main__":
    sys.exit(main())
