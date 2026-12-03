"""
Prompt comparison (AI-22, the prompts half): the same explanation cases explained with each prompt, and scored the same
way as AI-17, side by side - so a prompt is chosen on its numbers rather than on how its wording reads.

    python -m services.knowledge.compare_prompts

Every run shares the cases, the judge and the scoring. `--models` compares language models the same way.
"""

import argparse
import json
import pathlib
import sys

from services.knowledge import rag
from services.knowledge.evaluate_explanations import evaluate
from services.llm import ollama as llm


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cases", default="evaluation/explanation-cases.json")
    parser.add_argument("--out", default="evaluation/prompt-comparison.json")
    parser.add_argument("--prompts", nargs="+", default=list(rag.PROMPTS), choices=list(rag.PROMPTS))
    parser.add_argument("--models", nargs="+", default=[llm.MODEL])
    parser.add_argument("--judge", default=llm.MODEL, help="one judge for every run, so the runs are comparable")
    args = parser.parse_args()

    cases = json.loads(pathlib.Path(args.cases).read_text(encoding="utf-8"))
    runs = []
    for model in args.models:
        for prompt in args.prompts:
            result = evaluate(cases, model, args.judge, rag.PROMPTS[prompt])
            runs.append({"model": model, "prompt": prompt, **result})
            s = result["summary"]
            print(f"{model} / {prompt}: {s['explained']} explained, {s['withheld_by_output_check']} withheld, "
                  f"{s['refused_as_expected']} refused as expected; {s['pieces_cited']}/{s['pieces']} pieces cited; "
                  f"{s['reasons_mentioned']}/{s['reasons']} reasons mentioned; "
                  f"{s['claims_supported']}/{s['claims']} claims supported; "
                  f"a median of {s['median_seconds_per_explanation']} s, {s['tokens']} tokens", flush=True)

    pathlib.Path(args.out).write_text(json.dumps({"judge": args.judge, "runs": runs}, indent=2) + "\n",
                                      encoding="utf-8", newline="\n")
    for index, item in enumerate(cases):
        print(f"  {item['id']}: " + "; ".join(f"{run['prompt']} {run['cases'][index]['outcome']}" for run in runs))
    return 0


if __name__ == "__main__":
    sys.exit(main())
