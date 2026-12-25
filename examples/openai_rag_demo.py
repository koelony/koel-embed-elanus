"""OpenAI-compatible /v1/embeddings asymmetric retrieval demo for Elanus-1."""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from examples.embed_search import (  # noqa: E402
    DEFAULT_DOCUMENTS,
    DEFAULT_MODEL_ID,
    DEFAULT_QUERIES,
    cosine_similarity,
    format_query,
)


def build_embedding_payloads(
    queries: Sequence[str],
    documents: Sequence[str],
    prompt_name: str = "web_search_query",
) -> tuple[list[str], list[str]]:
    """Return (formatted_queries, raw_documents) for OpenAI-compatible embedding endpoints."""
    formatted_queries = [format_query(q, prompt_name=prompt_name) for q in queries]
    raw_documents = list(documents)
    return formatted_queries, raw_documents


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Call an OpenAI-compatible /v1/embeddings endpoint serving Elanus-1.")
    parser.add_argument("--base-url", default="http://127.0.0.1:8000/v1", help="OpenAI-compatible API base URL")
    parser.add_argument("--api-key", default="EMPTY", help="API key (default: EMPTY for local vLLM/TEI servers)")
    parser.add_argument("--model", default=DEFAULT_MODEL_ID, help=f"Served model name (default: {DEFAULT_MODEL_ID})")
    parser.add_argument("--prompt-name", default="web_search_query", help="Query instruction prompt name")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    from openai import OpenAI

    client = OpenAI(base_url=args.base_url, api_key=args.api_key)
    formatted_queries, raw_docs = build_embedding_payloads(DEFAULT_QUERIES, DEFAULT_DOCUMENTS, prompt_name=args.prompt_name)

    doc_resp = client.embeddings.create(model=args.model, input=raw_docs)
    query_resp = client.embeddings.create(model=args.model, input=formatted_queries)

    doc_vecs = [item.embedding for item in doc_resp.data]
    query_vecs = [item.embedding for item in query_resp.data]

    for q_idx, raw_query in enumerate(DEFAULT_QUERIES):
        print(f"\nQuery [{q_idx + 1}]: {raw_query}")
        scored = [(cosine_similarity(query_vecs[q_idx], doc_vecs[d_idx]), d_idx, doc) for d_idx, doc in enumerate(raw_docs)]
        scored.sort(key=lambda item: item[0], reverse=True)
        for rank, (score, d_idx, doc) in enumerate(scored, start=1):
            print(f"  #{rank} (score={score:.4f}) [doc {d_idx + 1}] {doc}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
