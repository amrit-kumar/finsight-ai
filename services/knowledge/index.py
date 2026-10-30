"""
Vector search over the knowledge chunks (AI-09): every chunk embedded by a small model on this machine and kept in
Qdrant, so a question finds the policy it is about even when the two share few words.

    python -m services.knowledge.index
    python -m services.knowledge.index --search "a card used at many shops within minutes"

The model is BAAI/bge-small-en-v1.5, quantised to ONNX and run on the CPU by fastembed: about 67 MB, downloaded once on
first use. Neither a question nor a document leaves the machine.
"""

import argparse
import functools
import json
import os
import pathlib
import sys
import uuid

from fastembed import TextEmbedding
from qdrant_client import QdrantClient, models

QDRANT = os.environ.get("FINSIGHT_QDRANT", "http://127.0.0.1:6333")
COLLECTION = "knowledge"
MODEL = "BAAI/bge-small-en-v1.5"
# BAAI's recommended prefix for a short query against longer passages; passages are embedded without it. Measured
# locally on 13 queries: the right source first for 11 with it, 9 without.
INSTRUCTION = "Represent this sentence for searching relevant passages: "


@functools.cache
def _model() -> TextEmbedding:
    return TextEmbedding(MODEL)


@functools.cache
def _client() -> QdrantClient:
    return QdrantClient(url=QDRANT)


def _passage(chunk: dict) -> str:
    # Title and section embedded with the text: a section called "What to do" means nothing without its policy.
    return f"{chunk['title']}. {chunk['section']}.\n{chunk['text']}"


def build(chunks: list[dict]) -> int:
    """Makes the collection match the chunks: each one upserted, anything no longer among them deleted. A point's id is
    derived from its chunk id, so building again from the same chunks changes nothing. Returns the points held."""
    client = _client()
    if not client.collection_exists(COLLECTION):
        client.create_collection(COLLECTION, vectors_config=models.VectorParams(
            size=client.get_embedding_size(MODEL), distance=models.Distance.COSINE))
    ids = [str(uuid.uuid5(uuid.NAMESPACE_URL, chunk["id"])) for chunk in chunks]
    vectors = _model().passage_embed([_passage(chunk) for chunk in chunks])
    client.upsert(COLLECTION, points=[models.PointStruct(id=point, vector=vector.tolist(), payload=chunk)
                                      for point, vector, chunk in zip(ids, vectors, chunks)])
    client.delete(COLLECTION, points_selector=models.FilterSelector(
        filter=models.Filter(must_not=[models.HasIdCondition(has_id=ids)])))
    return client.count(COLLECTION, exact=True).count


def search(query: str, limit: int = 3, kinds: tuple[str, ...] = ()) -> list[dict]:
    """The chunks closest in meaning to the query, closest first, each with its cosine similarity as `score`. `kinds`
    narrows the search to some kinds of document - policies and runbooks, say, leaving out forwarded messages."""
    vector = next(iter(_model().query_embed(INSTRUCTION + query)))
    # ponytail: filtered without a payload index, fine for a few hundred chunks; index "kind" when there are thousands.
    where = (models.Filter(must=[models.FieldCondition(key="kind", match=models.MatchAny(any=list(kinds)))])
             if kinds else None)
    hits = _client().query_points(COLLECTION, query=vector.tolist(), query_filter=where, limit=limit,
                                  with_payload=True).points
    return [{**hit.payload, "score": round(hit.score, 3)} for hit in hits]


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--chunks", default="data/knowledge-chunks.jsonl")
    parser.add_argument("--search", help="a question: prints the closest chunks instead of building the index")
    parser.add_argument("--limit", type=int, default=3)
    parser.add_argument("--kind", action="append", default=[], help="policy, runbook or inbox; repeat for several")
    args = parser.parse_args()

    if args.search:
        for hit in search(args.search, args.limit, tuple(args.kind)):
            print(f"{hit['score']:.3f}  {hit['id']}  ({hit['title']} / {hit['section']})")
        return 0

    path = pathlib.Path(args.chunks)
    if not path.is_file():
        print(f"no chunks at {path}: run python -m services.knowledge.ingest first", file=sys.stderr)
        return 1
    chunks = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    if not chunks:
        print(f"{path} holds no chunks", file=sys.stderr)
        return 1
    print(f"indexed {len(chunks)} chunks into '{COLLECTION}', which now holds {build(chunks)} points")
    return 0


if __name__ == "__main__":
    sys.exit(main())
