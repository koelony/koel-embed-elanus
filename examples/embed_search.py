"""Quick-start semantic search example for Elanus-1 (Hong Kong Cantonese Embedding)."""

from __future__ import annotations

import argparse
import math
from collections.abc import Sequence

DEFAULT_MODEL_ID = "koelony/Elanus-1-Harrier-0.6B-Embedding-Cantonese-HK"

PROMPTS: dict[str, str] = {
    "web_search_query": ("Instruct: Given a web search query, retrieve relevant passages that answer the query\nQuery: "),
    "sts_query": "Instruct: Retrieve semantically similar text\nQuery: ",
    "bitext_query": "Instruct: Retrieve parallel sentences\nQuery: ",
}

DEFAULT_QUERIES: list[str] = [
    "邊度整特區護照最快又唔使排長龍？",
    "點解間茶餐廳突然執笠？",
    "週末去邊度行山睇海景好？",
]

DEFAULT_DOCUMENTS: list[str] = [
    "香港市民可透過網上預約或自助申請站遞交香港特別行政區護照申請，一般處理時間為五個工作天。",
    "受租金上升及人手短缺影響，旺角多間老字號茶餐廳近期相繼宣布結業。",
    "麥理浩徑第二段風景優美，沿途可俯瞰浪茄灣及西灣海景，適合週末郊遊。",
]


def format_query(text: str, prompt_name: str = "web_search_query") -> str:
    """Format an asymmetric query with the required Harrier/Elanus instruction prefix."""
    if prompt_name not in PROMPTS:
        valid = ", ".join(sorted(PROMPTS))
        raise ValueError(f"Unsupported prompt_name={prompt_name!r}. Choose one of: {valid}")
    prefix = PROMPTS[prompt_name]
    if text.startswith(prefix):
        return text
    return f"{prefix}{text}"


def l2_normalize(vector: Sequence[float]) -> list[float]:
    """Return an L2-normalized copy of a vector."""
    norm = math.sqrt(sum(v * v for v in vector))
    if norm == 0.0:
        raise ValueError("Cannot L2-normalize a zero vector.")
    return [v / norm for v in vector]


def cosine_similarity(vec_a: Sequence[float], vec_b: Sequence[float]) -> float:
    """Compute cosine similarity between two equal-length vectors."""
    if len(vec_a) != len(vec_b):
        raise ValueError(f"Vector lengths do not match: {len(vec_a)} != {len(vec_b)}")
    a_norm = l2_normalize(vec_a)
    b_norm = l2_normalize(vec_b)
    return sum(x * y for x, y in zip(a_norm, b_norm, strict=True))


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run asymmetric Hong Kong Cantonese retrieval with Elanus-1 via sentence-transformers."
    )
    parser.add_argument("--model", default=DEFAULT_MODEL_ID, help=f"HF model ID or local path (default: {DEFAULT_MODEL_ID})")
    parser.add_argument(
        "--prompt-name",
        default="web_search_query",
        choices=sorted(PROMPTS),
        help="Query instruction prompt name (default: web_search_query)",
    )
    parser.add_argument("--device", default=None, help="Device override (e.g. cuda, cpu, mps). Default: auto.")
    parser.add_argument("--query", action="append", dest="queries", help="Query text (repeatable). Uses HK demo if omitted.")
    parser.add_argument("--doc", action="append", dest="docs", help="Document text (repeatable). Uses HK demo if omitted.")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    queries = args.queries if args.queries else DEFAULT_QUERIES
    docs = args.docs if args.docs else DEFAULT_DOCUMENTS

    import torch
    from sentence_transformers import SentenceTransformer

    model_kwargs = {"torch_dtype": torch.bfloat16} if torch.cuda.is_available() else {}
    model = SentenceTransformer(args.model, device=args.device, model_kwargs=model_kwargs)

    # Always apply the query prompt to queries and keep documents raw (no prefix).
    q_embs = model.encode(queries, prompt_name=args.prompt_name, normalize_embeddings=True)
    d_embs = model.encode(docs, normalize_embeddings=True)

    for q_idx, query in enumerate(queries):
        print(f"\nQuery [{q_idx + 1}]: {query}")
        scored = [
            (cosine_similarity(q_embs[q_idx].tolist(), d_embs[d_idx].tolist()), d_idx, doc) for d_idx, doc in enumerate(docs)
        ]
        scored.sort(key=lambda item: item[0], reverse=True)
        for rank, (score, d_idx, doc) in enumerate(scored, start=1):
            print(f"  #{rank} (score={score:.4f}) [doc {d_idx + 1}] {doc}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
