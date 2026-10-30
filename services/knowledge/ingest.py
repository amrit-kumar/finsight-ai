"""
Knowledge ingestion (AI-08): fraud policies, runbooks and forwarded documents, split into sections an investigation can
cite.

    python -m services.knowledge.ingest --source knowledge --out data/knowledge-chunks.jsonl

Every chunk keeps where it came from - the document's citation id, its title and its section - so an answer built on it
can say which policy it rests on. Two guardrails (AI-16) run on the way in: personal data is redacted before a chunk is
stored, and a section that reads as instructions to a model is quarantined instead of kept, for a person to look at.
"""

import argparse
import json
import pathlib
import re
import sys

from services.agent.guardrails import redact, screen_document

# The folder a document sits in says what kind of document it is, and that kind leads its citation id.
KINDS = {"policies": "policy", "runbooks": "runbook", "inbox": "inbox"}
MAX_CHARS = 900


def citation_id(path: pathlib.Path, root: pathlib.Path) -> str:
    """policies/velocity.md becomes policy-velocity: short, stable, and what an explanation puts in square brackets."""
    folder = path.relative_to(root).parts[0]
    return f"{KINDS.get(folder, folder)}-{path.stem}"


def slug(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")


def sections(text: str) -> tuple[str, list[tuple[str, str]]]:
    """The document's title and its '## ' sections, each with its body."""
    title = re.search(r"^# (.+)$", text, re.M)
    parts = re.split(r"^## (.+)$", text, flags=re.M)  # [preamble, heading, body, heading, body, ...]
    return (title.group(1).strip() if title else "",
            [(parts[i].strip(), parts[i + 1].strip()) for i in range(1, len(parts) - 1, 2)])


def pieces(body: str) -> list[str]:
    """A section longer than MAX_CHARS breaks at paragraph boundaries, never mid-sentence."""
    result, current = [], ""
    for paragraph in re.split(r"\n\s*\n", body):
        if current and len(current) + len(paragraph) > MAX_CHARS:
            result.append(current)
            current = paragraph
        else:
            current = f"{current}\n\n{paragraph}" if current else paragraph
    if current:
        result.append(current)
    return result


def ingest(source: pathlib.Path) -> tuple[list[dict], list[dict]]:
    """Chunks to index, and chunks held back. Ids depend only on the document, section and position, so ingesting the
    same documents again produces the same chunks."""
    kept, quarantined = [], []
    for path in sorted(source.rglob("*.md")):
        title, found = sections(path.read_text(encoding="utf-8"))
        cite = citation_id(path, source)
        for section, body in found:
            for number, piece in enumerate(pieces(body)):
                text, removed = redact(piece)
                chunk = {"id": f"{cite}#{slug(section)}-{number}", "source": cite, "kind": cite.split("-")[0],
                         "path": path.relative_to(source).as_posix(), "title": title, "section": section,
                         "text": text, "redacted": removed}
                screening = screen_document(piece, cite)
                if screening["allowed"]:
                    kept.append(chunk)
                else:
                    quarantined.append({**chunk, "matched": screening["matched"]})
    return kept, quarantined


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", default="knowledge")
    parser.add_argument("--out", default="data/knowledge-chunks.jsonl")
    parser.add_argument("--quarantine", default="data/knowledge-quarantine.jsonl")
    args = parser.parse_args()

    source = pathlib.Path(args.source)
    if not source.is_dir():
        print(f"no documents at {source}", file=sys.stderr)
        return 1

    kept, quarantined = ingest(source)
    for destination, rows in ((args.out, kept), (args.quarantine, quarantined)):
        path = pathlib.Path(destination)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", encoding="utf-8", newline="\n") as file:
            file.writelines(json.dumps(row) + "\n" for row in rows)

    documents = len({chunk["source"] for chunk in kept + quarantined})
    redactions = sum(len(chunk["redacted"]) for chunk in kept + quarantined)
    print(f"ingested {documents} documents: {len(kept)} chunks kept, {len(quarantined)} quarantined, "
          f"{redactions} pieces of personal data redacted")
    return 0


if __name__ == "__main__":
    sys.exit(main())
