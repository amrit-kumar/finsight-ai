"""
Retrieval evaluation (AI-17, the part that needs no language model): a fixed question set run against the knowledge
index, scored for relevancy - does the right document come first - and for the evidence AI-10 keeps: from the right
document when there is one, and none at all when the knowledge does not answer the question.

    python -m services.knowledge.evaluate

Faithfulness and groundedness of generated explanations join this once a model generates them.
"""

import argparse
import json
import pathlib
import sys

from services.knowledge import rag
from services.knowledge.index import MODEL, search

DEPTH = 5  # ranks looked at for the reciprocal rank; a right document below this counts as not found


def evaluate(questions: list[dict]) -> dict:
    rows = []
    for item in questions:
        hits = search(item["query"], DEPTH, rag.KINDS)
        ranked = [hit["source"] for hit in hits]
        rank = next((position for position, source in enumerate(ranked, 1) if source in item["sources"]), None)
        evidence = [passage["source"] for passage in rag.gather([item["query"]])["evidence"]]
        rows.append({"query": item["query"], "expected": item["sources"], "ranked": ranked[:3],
                     "best_score": hits[0]["score"], "rank": rank, "evidence": evidence})

    answerable = [row for row in rows if row["expected"]]
    unanswerable = [row for row in rows if not row["expected"]]
    kept = [(source, row["expected"]) for row in answerable for source in row["evidence"]]
    summary = {
        "model": MODEL,
        "evidence_floor": rag.FLOOR,
        "answerable_questions": len(answerable),
        "right_document_first": sum(row["rank"] == 1 for row in answerable),
        "right_document_in_top_three": sum(row["rank"] is not None and row["rank"] <= 3 for row in answerable),
        "mean_reciprocal_rank": round(sum(1 / row["rank"] for row in answerable if row["rank"]) / len(answerable), 3),
        "evidence_passages_kept": len(kept),
        "evidence_from_a_right_document": sum(source in expected for source, expected in kept),
        "answerable_left_without_evidence": sum(not row["evidence"] for row in answerable),
        "unanswerable_questions": len(unanswerable),
        "unanswerable_given_evidence": sum(bool(row["evidence"]) for row in unanswerable),
        "lowest_best_score_answerable": min(row["best_score"] for row in answerable),
        "highest_best_score_unanswerable": max((row["best_score"] for row in unanswerable), default=None),
    }
    return {"summary": summary, "questions": rows}


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--questions", default="evaluation/retrieval-questions.json")
    parser.add_argument("--out", default="evaluation/retrieval-results.json")
    args = parser.parse_args()

    result = evaluate(json.loads(pathlib.Path(args.questions).read_text(encoding="utf-8")))
    pathlib.Path(args.out).write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8", newline="\n")

    s = result["summary"]
    print(f"{s['answerable_questions']} questions the knowledge answers: the right document first for "
          f"{s['right_document_first']}, in the top three for {s['right_document_in_top_three']}; "
          f"mean reciprocal rank {s['mean_reciprocal_rank']}")
    print(f"evidence kept above the {s['evidence_floor']} floor: {s['evidence_from_a_right_document']} of "
          f"{s['evidence_passages_kept']} passages from a right document; {s['answerable_left_without_evidence']} "
          f"answerable questions left with none")
    print(f"{s['unanswerable_questions']} questions it does not answer: {s['unanswerable_given_evidence']} given evidence "
          f"anyway")
    print(f"best score: lowest for an answerable question {s['lowest_best_score_answerable']}, highest for an "
          f"unanswerable one {s['highest_best_score_unanswerable']}")
    for row in result["questions"]:
        if row["expected"] and row["rank"] != 1:
            print(f"  not first: {row['query']!r} ranked {row['ranked']}, expected {row['expected']}")
        wrong = [source for source in row["evidence"] if source not in row["expected"]]
        if wrong:
            print(f"  evidence from another document: {row['query']!r} kept {wrong}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
