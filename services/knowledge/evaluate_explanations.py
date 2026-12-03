"""
Explanation evaluation (AI-17, the half that needs the model): a fixed set of cases explained by the local model, and
each explanation scored three ways.

    python -m services.knowledge.evaluate_explanations

- Citation groundedness, by rule: whether the explanation passes AI-16's output check - it cites, and cites only sources
  it was given - and how many of its paragraphs and list items carry a citation.
- Coverage, by rule: which of the case's reasons the explanation mentions.
- Faithfulness, judged: a model lists the explanation's claims and says whether the reasons or the evidence support each.

A small model is a weak judge, so it is asked only for what a rule cannot do. Asked to name the reasons an explanation
addressed, it named the policies instead; coverage is a rule now for that reason. Its verdicts are kept claim by claim in
the results file, for a person to check.
"""

import argparse
import json
import pathlib
import re
import statistics
import sys

from services.agent.guardrails import CITATION
from services.knowledge import rag
from services.llm import ollama as llm

JUDGE = """You check an explanation of a flagged transaction against what it was written from.

Reasons the fraud model gave:
{reasons}

Evidence:
{evidence}

Explanation:
{explanation}

List each factual claim the explanation makes, and say whether the reasons or the evidence support it."""

VERDICT = {"type": "object", "required": ["claims"], "properties": {
    "claims": {"type": "array", "items": {"type": "object", "required": ["claim", "supported"], "properties": {
        "claim": {"type": "string"}, "supported": {"type": "boolean"}}}}}}

ONLY_CITATIONS = re.compile(r"(\[[a-z0-9][a-z0-9-]*\][\s,;.]*)+")
LIST_ITEM = re.compile(r"(\d+\.|[-*])\s")


def pieces(text: str) -> list[str]:
    """Paragraphs and list items: the pieces a citation is written to cover. A line holding nothing but citations belongs
    to the piece before it, which is where the model tends to put them. Pieces under four words are headings."""
    found, fresh = [], True
    for line in (raw.strip() for raw in text.splitlines()):
        if not line:
            fresh = True
        elif found and ONLY_CITATIONS.fullmatch(line):
            found[-1] += " " + line
        elif fresh or not found or LIST_ITEM.match(line):
            found.append(line)
            fresh = False
        else:
            found[-1] += " " + line
    return [piece for piece in found if len(piece.split()) >= 4]


# Small figures a model tends to write out: "four transactions in the last hour", not "4 transactions".
NUMBER_WORDS = ["zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten", "eleven", "twelve",
                "thirteen", "fourteen", "fifteen", "sixteen", "seventeen", "eighteen", "nineteen", "twenty"]


def mentions(text: str, reason: str) -> bool:
    """Whether an explanation mentions a reason: every figure in it (525, 4.8, or "four" for 4), or its longest word when
    it has no figure. A mention is not an explanation - it is the part of one that a rule can check."""
    figures = re.findall(r"\d+(?:\.\d+)?", reason)
    if figures:
        return all(re.search(rf"(?<![\d.]){re.escape(figure)}(?!\d|\.\d)", text)
                   or (figure.isdigit() and int(figure) < len(NUMBER_WORDS)
                       and re.search(rf"\b{NUMBER_WORDS[int(figure)]}\b", text, re.IGNORECASE))
                   for figure in figures)
    return max(re.findall(r"[a-z]+", reason.lower()), key=len) in text.lower()


def judge(result: dict, reasons: list[str], model: str) -> dict:
    prompt = JUDGE.format(reasons="\n".join(f"- {reason}" for reason in reasons),
                          evidence="\n\n".join(f"[{p['source']}] {p['text']}" for p in result["evidence"]),
                          explanation=result["draft"])
    reply = llm.chat([{"role": "user", "content": prompt}], model=model, format=VERDICT)
    try:
        return {"claims": json.loads(reply["content"])["claims"], "usage": reply["usage"]}
    except (json.JSONDecodeError, KeyError):  # counted as nothing judged, and kept so the failure is visible
        return {"claims": [], "unreadable": reply["content"][:300], "usage": reply["usage"]}


def evaluate(cases: list[dict], model: str, judge_model: str, template: str = rag.PROMPT) -> dict:
    rows = []
    for item in cases:
        result = rag.explain(item["reasons"], model=model, template=template)
        row = {"id": item["id"], "expected": item.get("expect", "explanation")}
        if result["refusal"]:
            rows.append({**row, "outcome": "refused"})
            continue
        written = pieces(result["draft"])
        searched = [reason for reason in item["reasons"] if not reason.startswith(rag.NOT_SEARCHED)]
        verdict = judge(result, searched, judge_model)
        rows.append({**row, "outcome": "explained" if result["explanation"] else "withheld", "check": result["check"],
                     "pieces": len(written), "pieces_cited": sum(bool(CITATION.search(piece)) for piece in written),
                     "reasons": len(searched),
                     "reasons_mentioned": sum(mentions(result["draft"], reason) for reason in searched),
                     "claims": verdict["claims"], "claims_supported": sum(claim["supported"] for claim in verdict["claims"]),
                     "draft": result["draft"], "usage": result["usage"], "judge_usage": verdict["usage"],
                     **({"judge_unreadable": verdict["unreadable"]} if "unreadable" in verdict else {})})

    written = [row for row in rows if row["outcome"] != "refused"]
    total = lambda key: sum(row[key] for row in written)  # noqa: E731
    summary = {
        "model": model, "judge": judge_model, "cases": len(rows),
        "refused_as_expected": sum(row["outcome"] == "refused" and row["expected"] == "refusal" for row in rows),
        "refused_unexpectedly": sum(row["outcome"] == "refused" and row["expected"] != "refusal" for row in rows),
        "explained": sum(row["outcome"] == "explained" for row in rows),
        "withheld_by_output_check": sum(row["outcome"] == "withheld" for row in rows),
        "pieces": total("pieces"), "pieces_cited": total("pieces_cited"),
        "reasons": total("reasons"), "reasons_mentioned": total("reasons_mentioned"),
        "claims": sum(len(row["claims"]) for row in written), "claims_supported": total("claims_supported"),
        "median_seconds_per_explanation": round(statistics.median(row["usage"]["seconds"] for row in written), 1)
        if written else None,
        "tokens": sum(row["usage"]["prompt_tokens"] + row["usage"]["completion_tokens"] for row in written),
    }
    return {"summary": summary, "cases": rows}


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cases", default="evaluation/explanation-cases.json")
    parser.add_argument("--out", default="evaluation/explanation-results.json")
    parser.add_argument("--model", default=llm.MODEL)
    parser.add_argument("--judge", default=llm.MODEL, help="the model that judges faithfulness")
    args = parser.parse_args()

    result = evaluate(json.loads(pathlib.Path(args.cases).read_text(encoding="utf-8")), args.model, args.judge)
    pathlib.Path(args.out).write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8", newline="\n")

    s = result["summary"]
    print(f"{s['cases']} cases, explained by {s['model']} and judged by {s['judge']}: {s['explained']} explained, "
          f"{s['withheld_by_output_check']} withheld by the output check, {s['refused_as_expected']} refused as expected, "
          f"{s['refused_unexpectedly']} refused unexpectedly")
    print(f"citation groundedness: {s['pieces_cited']} of {s['pieces']} paragraphs and list items cite a source")
    print(f"coverage: {s['reasons_mentioned']} of {s['reasons']} reasons mentioned")
    print(f"faithfulness (judged): {s['claims_supported']} of {s['claims']} claims supported")
    print(f"a median of {s['median_seconds_per_explanation']} s per explanation, {s['tokens']} tokens in all")
    for row in result["cases"]:
        if row["outcome"] == "refused":
            print(f"  {row['id']}: refused (expected {row['expected']})")
        else:
            print(f"  {row['id']}: {row['outcome']}; {row['pieces_cited']}/{row['pieces']} pieces cited; "
                  f"{row['reasons_mentioned']}/{row['reasons']} reasons mentioned; "
                  f"{row['claims_supported']}/{len(row['claims'])} claims supported; "
                  f"check {row['check']['problems'] or 'passed'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
