# Elanus-1 (Hong Kong Cantonese Embedding)

**Elanus-1** ([`koelony/Elanus-1-Harrier-0.6B-Embedding-Cantonese-HK`](https://huggingface.co/koelony/Elanus-1-Harrier-0.6B-Embedding-Cantonese-HK)) is a lightweight 0.6B multilingual text embedding model fine-tuned from [`microsoft/harrier-oss-v1-0.6b`](https://huggingface.co/microsoft/harrier-oss-v1-0.6b) (Qwen3-0.6B backbone, 1024-dim, 32K native max position embeddings with a 4,096-token default truncation in `sentence_bert_config.json`, **MIT License**) by **Koelony** for Hong Kong Cantonese (`yue-HK`), Traditional Chinese (`zh-HK` / `zh-TW`), Cantonese-English code-switching, and cross-lingual retrieval (including English and Japanese).

With only **0.6B parameters (`1,136.9 MiB` / `1.19 GB` decimal in BF16)**, Elanus-1 scores **80.28** on the locked 21-task **HK-Bench v2 (AMEND1)** test suite, beating **`BAAI/bge-m3` (+3.38 pt)**, base **`microsoft/harrier-oss-v1-0.6b` (+3.00 pt)**, and the 6.7x larger **`Qwen/Qwen3-Embedding-4B` (+1.46 pt)** while improving general multilingual and Japanese guardrails on average (+0.85 pt over base Harrier-0.6B, `69.37 -> 70.22`).

## Key Highlights

- **Colloquial Hong Kong Cantonese & Long-Document Gains**: Over base `harrier-oss-v1-0.6b`, Elanus-1 gains **+4.97 pt** on colloquial HK speech & food reviews (Class A: `yt_title2transcript_test` +4.05 pt, `foodie_blind_test` +5.89 pt), **+3.05 pt** on HK News (Class B), **+3.31 pt** on 4,096-token long-document transcripts (Class G), **+4.91 pt** on private real-world retrieval (Class H / `QPR-1`), and **+1.54 pt** on cross-register Cantonese & HK-English mixed queries -> formal docs (Class D: `drcd_mix` +1.57 pt, `drcd_yue` +1.55 pt, `rthk_yue2body_test` +1.52 pt).
- **Multilingual & Japanese Guardrail Retention**: Trained with multilingual replay regularization on commercial-clean data so the 8-task English, Mandarin, and Japanese guardrails **improve on average (+0.85 pt, `69.37 -> 70.22`)**, with all three Japanese government-document retrieval tasks rising (`+1.77` to `+2.46 pt`) alongside a small **-0.25 pt** dip on Japanese STS (`sts_jsts_ja`: `83.69 -> 83.44`).
- **Context Length & Local-First Footprint**: `1,136.9 MiB` (`1.19 GB` decimal) in BF16, 1024-dim L2-normalized vectors (same dimensionality as `BAAI/bge-m3`), pairing cleanly with `BAAI/bge-reranker-v2-m3` in two-stage RAG or AI agent memory pipelines. The Qwen3 backbone natively defines `max_position_embeddings = 32,768`, while the bundled `sentence_bert_config.json` defaults to **`4,096` tokens** (the max evaluated length in Class G; override via `model.max_seq_length` at inference if needed).
- **MIT License**: Permissive commercial and research use.

## Benchmark Results (HK-Bench v2 Locked Test)

All scores below are measured on the locked `HK-Bench v2 (AMEND1)` test split with identical evaluation code and splits, applying each model's official prompting protocol (identical Harrier/Qwen3 asymmetric query instructions for `harrier-oss-v1-0.6b`, `Qwen3-Embedding-4B`, and `Elanus-1`; no instruction prefix for symmetric `BAAI/bge-m3`).

**Single-shot evaluation protocol**: The frozen test split was evaluated earlier (Nov 21, 2026) for the static baselines (`BAAI/bge-m3`, `microsoft/harrier-oss-v1-0.6b`, `Qwen/Qwen3-Embedding-4B`) and an earlier candidate; `Elanus-1` itself was tuned and selected strictly on `*_dev` and evaluated **once (single-shot per candidate checkpoint)** on the frozen test split on Dec 25, 2026. Full per-task results are in [`benchmarks/`](benchmarks/): the [report](benchmarks/REPORT_ELANUS1_GATE4_20261225.md) and the [JSON file](benchmarks/RESULTS_ELANUS1_GATE4_20261225.json).

Bold marks the highest-scoring model in each column.

| Model | Params | Overall (`public+local`, 21 tasks) | Delta vs `bge-m3` | Non-QPR-1 (`Classes A-G`, 18 tasks) | Strict Public-Only (10 tasks) | Excl. `SIB200Classification.v3` (20 tasks) | Retrieval (13 tasks) | Multilingual Guardrails (8 EN/ZH/JA) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `BAAI/bge-m3` | 0.57B | 76.90 | 0.00 | 81.45 | 77.97 | 77.82 | 84.44 | 66.39 |
| `microsoft/harrier-oss-v1-0.6b` | 0.6B | 77.28 | +0.38 | 82.11 | 79.55 | 78.18 | 85.17 | 69.37 |
| `Qwen/Qwen3-Embedding-4B` | 4.0B | 78.82 | +1.92 | 83.60 | 79.32 | 79.76 | 86.97 | **72.68** |
| `koelony/Elanus-1-Harrier-0.6B-Embedding-Cantonese-HK` | 0.6B | **80.28** | **+3.38** | **84.90** | **81.13** | **81.19** | **88.05** | 70.22 |

**Scope & sensitivity notes**:
- **Non-QPR-1 (`Classes A-G`, 18 tasks)** equals all 21 tasks minus the 3 private `QPR-1` tasks (Class H): **10 strict public benchmark tasks**, **7 locally collected public-web HK tasks** (YouTube, OpenRice, RTHK, YueWiki), and **1 local ASR multi-hypothesis task**. On the **10-task Strict Public-Only** slice alone, `Elanus-1` scores **81.13** vs `bge-m3` 77.97, `harrier-0.6b` 79.55, and `Qwen3-Emb-4B` 79.32.
- **Upstream `SIB200Classification.v3` handling**: Upstream MTEB flags `SIB200Classification.v3` as having dataset/label issues. Because `HK-Bench v2 (AMEND1)` locked its 21-task protocol prior to candidate evaluation, we retained it unmodified across all models at its pre-registered `1/60` (`1.67%`) weight (shared with `SIB200ClusteringS2S` as a single FLORES-family unit) and also report the **20-task sensitivity score excluding `SIB200Classification.v3`**: **81.19** vs `bge-m3` 77.82 (+3.37), `harrier-0.6b` 78.18 (+3.01), and `Qwen3-Emb-4B` 79.76 (+1.43); rankings and margins are unchanged.

### Per-Class Breakdown (`HK-Bench v2` Test)

Bold marks the highest score in each row across all four models.

| Class | Focus | `bge-m3` | `harrier-0.6b` | `Qwen3-Emb-4B` | `Elanus-1` | Delta vs `harrier-0.6b` |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| Class A (25%) | Colloquial HK YouTube & Food Reviews | 79.78 | 78.04 | **83.31** | 83.02 | +4.97 |
| Class B (15%) | HK News (RTHK) Title & Blind Retrieval | 86.44 | 86.20 | 85.63 | **89.25** | +3.05 |
| Class C (10%) | YueWiki QA & Traditional Chinese QA (`DRCD`) | 89.43 | 91.92 | 91.68 | **92.16** | +0.24 |
| Class D (15%) | Cross-Register Cantonese & HK-English Mixed -> Formal Docs | 83.95 | 86.33 | 87.19 | **87.87** | +1.54 |
| Class E (10%) | Cantonese / Chinese / Multilingual Bitext Mining | 98.92 | 98.36 | 98.17 | **99.28** | +0.92 |
| Class F (10%) | Classification, Clustering & ASR Multi-Hyp | 54.12 | 54.60 | 53.45 | **57.53** | +2.93 |
| Class G (5%) | Long-Document HK Transcript (4,096 tok) | 71.11 | 80.50 | 83.25 | **83.81** | +3.31 |
| Class H (10%) | Private Real-World Query-Passage Retrieval (`QPR-1`) | 35.99 | 33.81 | 35.81 | **38.72** | +4.91 |

### Japanese & Cross-Lingual Guardrails

Multilingual and Japanese guardrails improve on average (+0.85 pt vs base `harrier-oss-v1-0.6b`, `69.37 -> 70.22`), with all 3 Japanese gov-doc retrieval tasks rising (`+1.77` to `+2.46 pt`) and a small `-0.25 pt` dip on `sts_jsts_ja` (`83.69 -> 83.44`). Bold marks the highest score in each row.

| Task | Description | `bge-m3` | `harrier-0.6b` | `Qwen3-Emb-4B` | `Elanus-1` |
| :--- | :--- | :---: | :---: | :---: | :---: |
| `sts_jsts_ja` | Japanese STS | 80.02 | 83.69 | **85.45** | 83.44 |
| `jagov_src` | Japanese -> Japanese Gov Docs | 70.15 | 70.37 | 72.01 | **72.14** |
| `jagov_yue` | Cantonese -> Japanese Gov Docs | 62.02 | 63.17 | **67.51** | 65.63 |
| `jagov_mix` | HK Mixed -> Japanese Gov Docs | 63.63 | 62.16 | **66.36** | 64.60 |
| **Guardrails Mean (8 tasks)** | `STS-B`, `LCQMC`, `JSTS`, `NFCorpus`, `SciFact`, `JaGov x3` | 66.39 | 69.37 | **72.68** | 70.22 |

## Quantized & Edge Formats (GGUF / ONNX / MLX)

Official pre-quantized builds verified against the BF16 PyTorch baseline (`1,136.9 MiB`) on 64 Cantonese/multilingual parity texts and Hong Kong retrieval suites (binary sizes reported in exact `MiB = bytes / 1024^2`):

| Format | Repository | Recommended Build | Size (MiB) | Mean Cos vs BF16 | Runtime |
| :--- | :--- | :--- | ---: | ---: | :--- |
| **GGUF** | [`koelony/Elanus-1-Harrier-0.6B-Embedding-Cantonese-HK-GGUF`](https://huggingface.co/koelony/Elanus-1-Harrier-0.6B-Embedding-Cantonese-HK-GGUF) | `Q8_0` (also `BF16` 1,142.7, `F16` 1,142.7, `Q6_K` 472.2, `Q5_K_M` 423.8, `Q4_K_M` 378.3 MiB) | 609.8 MiB | 0.9995 | `llama.cpp`, Ollama, LM Studio |
| **ONNX** | [`koelony/Elanus-1-Harrier-0.6B-Embedding-Cantonese-HK-ONNX`](https://huggingface.co/koelony/Elanus-1-Harrier-0.6B-Embedding-Cantonese-HK-ONNX) | `onnx/model_fp16.onnx` (also `FP32` 2,274.1, `Q4` 863.2 MiB) | 1,137.2 MiB | 0.9998 | ONNX Runtime, WebGPU |
| **MLX (Apple Silicon)** | [`koelony/Elanus-1-Harrier-0.6B-Embedding-Cantonese-HK-MLX-8bit`](https://huggingface.co/koelony/Elanus-1-Harrier-0.6B-Embedding-Cantonese-HK-MLX-8bit) | `8-bit` (group 64, 11.1 ms on M4 Max) | 604.1 MiB | 0.9995 | `mlx-embeddings` |
| **MLX Compact** | [`koelony/Elanus-1-Harrier-0.6B-Embedding-Cantonese-HK-MLX-6bit`](https://huggingface.co/koelony/Elanus-1-Harrier-0.6B-Embedding-Cantonese-HK-MLX-6bit) | `6-bit` (group 64, 10.7 ms on M4 Max) | 462.0 MiB | 0.9976 | `mlx-embeddings` |

*Note*: Base BF16 (`koelony/Elanus-1-Harrier-0.6B-Embedding-Cantonese-HK`, `1,136.9 MiB`) also loads directly in `mlx-embeddings` (`mean_cos = 0.9998`, 12.3 ms on M4 Max). ONNX dynamic `INT8` (`0.9199` cos) and MLX affine `4-bit` (`0.9664` cos) were intentionally excluded after failing parity verification.

## Important: Asymmetric Query Prompting Required

Unlike symmetric encoders such as `BAAI/bge-m3`, **Elanus-1 is an instruction-tuned asymmetric retrieval model**.

- **Queries**: Always prepend the instruction prefix (for example `prompt_name="web_search_query"`).
- **Documents / Passages**: Always embed as raw text with **no prefix**.
- **Hybrid Search (BM25 / Rerankers)**: Keep BM25 and second-stage rerankers (such as `BAAI/bge-reranker-v2-m3`) on raw query text; only the dense vector query embedding call should receive the instruction prefix.
- **Default Truncation**: `sentence_bert_config.json` defaults to `max_seq_length = 4096` (max evaluated length in Class G; the Qwen3 backbone natively supports `max_position_embeddings = 32,768`, and `model.max_seq_length` can be overridden at inference if needed).

Omitting the query instruction significantly reduces cross-lingual and RAG retrieval accuracy.

## Quick Start

### 1. Download and Verify Weights (Optional Local Copy)

```bash
./scripts/download_from_hf.sh
```

The script downloads `koelony/Elanus-1-Harrier-0.6B-Embedding-Cantonese-HK` into `./models/Elanus-1-Harrier-0.6B-Embedding-Cantonese-HK` and verifies `SHA256SUMS.txt` automatically.

### 2. Run the `sentence-transformers` Demo

Requires `transformers >= 4.51` (Qwen3 architecture support) and `sentence-transformers >= 3.3`:

```bash
pip install -e ".[inference]"
python examples/embed_search.py
```

Or query custom text directly:

```bash
python examples/embed_search.py \
  --query "邊度整特區護照最快又唔使排長龍？" \
  --doc "香港市民可透過網上預約或自助申請站遞交香港特別行政區護照申請。" \
  --doc "麥理浩徑第二段風景優美，適合週末行山郊遊。"
```

### 3. OpenAI-Compatible `/v1/embeddings` (vLLM / TEI / Agent Memory)

```bash
pip install -e ".[openai]"
python examples/openai_rag_demo.py --base-url http://127.0.0.1:8000/v1
```

### 4. Instruction Prompt Reference

All prompts match `microsoft/harrier-oss-v1-0.6b` and are pre-configured in `config_sentence_transformers.json`:

| `prompt_name` | Prefix | Use Case |
| :--- | :--- | :--- |
| `web_search_query` | `Instruct: Given a web search query, retrieve relevant passages that answer the query\nQuery: ` | Retrieval / RAG / Agent Memory |
| `sts_query` | `Instruct: Retrieve semantically similar text\nQuery: ` | Semantic similarity / clustering / classification |
| `bitext_query` | `Instruct: Retrieve parallel sentences\nQuery: ` | Parallel sentence mining |
| *(document)* | *(empty string)* | Documents / passages / knowledge chunks |

## Development & Tests

```bash
pip install -e ".[dev]"
ruff check .
ruff format --check .
pytest -q
```

## License

MIT License. Built on [`microsoft/harrier-oss-v1-0.6b`](https://huggingface.co/microsoft/harrier-oss-v1-0.6b) (MIT License) by **Koelony**.
