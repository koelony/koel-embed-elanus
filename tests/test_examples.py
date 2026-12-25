"""Pure-CPU offline unit tests for Elanus-1 quick-start scripts and repo contracts."""

from __future__ import annotations

import math
import re
import subprocess
from pathlib import Path

import pytest

from examples.embed_search import (
    DEFAULT_MODEL_ID,
    PROMPTS,
    cosine_similarity,
    format_query,
    l2_normalize,
    parse_args,
)
from examples.openai_rag_demo import build_embedding_payloads

REPO_ROOT = Path(__file__).resolve().parent.parent


def test_format_query_prepends_instruction_and_is_idempotent() -> None:
    raw = "邊間茶餐廳執笠？"
    formatted = format_query(raw, prompt_name="web_search_query")
    assert formatted.startswith(PROMPTS["web_search_query"])
    assert formatted.endswith(raw)
    assert format_query(formatted, prompt_name="web_search_query") == formatted


def test_format_query_rejects_unknown_prompt_name() -> None:
    with pytest.raises(ValueError, match="Unsupported prompt_name"):
        format_query("hello", prompt_name="nonexistent_prompt")


def test_build_embedding_payloads_prefixes_queries_only() -> None:
    queries = ["整特區護照要點 book？"]
    docs = ["香港市民可透過網上預約遞交香港特別行政區護照申請。"]
    q_payload, d_payload = build_embedding_payloads(queries, docs)
    assert q_payload == [PROMPTS["web_search_query"] + queries[0]]
    assert d_payload == docs
    assert not d_payload[0].startswith("Instruct:")


def test_l2_normalize_and_cosine_similarity() -> None:
    normed = l2_normalize([3.0, 4.0])
    assert math.isclose(normed[0], 0.6, rel_tol=1e-9)
    assert math.isclose(normed[1], 0.8, rel_tol=1e-9)
    assert math.isclose(cosine_similarity([1.0, 0.0], [1.0, 0.0]), 1.0, rel_tol=1e-9)
    assert math.isclose(cosine_similarity([1.0, 0.0], [0.0, 1.0]), 0.0, rel_tol=1e-9)

    with pytest.raises(ValueError, match="zero vector"):
        l2_normalize([0.0, 0.0])

    with pytest.raises(ValueError, match="lengths do not match"):
        cosine_similarity([1.0, 2.0], [1.0])


def test_cli_defaults_match_canonical_hf_repo_id() -> None:
    args = parse_args([])
    assert args.model == "koelony/Elanus-1-Harrier-0.6B-Embedding-Cantonese-HK"
    assert args.model == DEFAULT_MODEL_ID
    assert args.prompt_name == "web_search_query"


def test_sha256sums_file_format() -> None:
    sha_file = REPO_ROOT / "SHA256SUMS.txt"
    lines = [line.strip() for line in sha_file.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert len(lines) >= 4
    filenames = set()
    for line in lines:
        match = re.fullmatch(r"([0-9a-f]{64})  (.+)", line)
        assert match is not None, f"Invalid SHA256SUMS line: {line!r}"
        filenames.add(match.group(2))
    assert "model.safetensors" in filenames
    assert "tokenizer.json" in filenames
    assert "config_sentence_transformers.json" in filenames


def test_download_script_syntax_and_help() -> None:
    script = REPO_ROOT / "scripts" / "download_from_hf.sh"
    syntax = subprocess.run(["bash", "-n", str(script)], capture_output=True, text=True, check=False)
    assert syntax.returncode == 0, syntax.stderr

    help_run = subprocess.run(["bash", str(script), "--help"], capture_output=True, text=True, check=False)
    assert help_run.returncode == 0, help_run.stderr
    assert DEFAULT_MODEL_ID in help_run.stdout


def test_no_em_or_en_dashes_and_canonical_repo_in_readme() -> None:
    text_files = [
        REPO_ROOT / "README.md",
        REPO_ROOT / "examples" / "embed_search.py",
        REPO_ROOT / "examples" / "openai_rag_demo.py",
        REPO_ROOT / "scripts" / "download_from_hf.sh",
    ]
    for path in text_files:
        content = path.read_text(encoding="utf-8")
        assert "—" not in content and "–" not in content and "―" not in content, f"Dash found in {path}"
        assert DEFAULT_MODEL_ID in content or path.name == "openai_rag_demo.py"
