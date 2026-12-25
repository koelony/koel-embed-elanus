# Elanus-1 (Hong Kong Cantonese Embedding)

**Elanus-1** ([`koelony/Elanus-1-Harrier-0.6B-Embedding-Cantonese-HK`](https://huggingface.co/koelony/Elanus-1-Harrier-0.6B-Embedding-Cantonese-HK)) is a lightweight 0.6B multilingual text embedding model fine-tuned from [`microsoft/harrier-oss-v1-0.6b`](https://huggingface.co/microsoft/harrier-oss-v1-0.6b) (Qwen3-0.6B backbone, 1024-dim, 32K context, **MIT License**) by **Koelony** for Hong Kong Cantonese (`yue-HK`), Traditional Chinese (`zh-HK` / `zh-TW`), Cantonese-English code-switching, and cross-lingual retrieval (including English and Japanese).

With only **0.6B parameters (~1.19 GB in BF16)**, Elanus-1 scores **80.28** on the locked 21-task **HK-Bench v2** test suite, beating **`BAAI/bge-m3` (+3.38 pt)**, base **`microsoft/harrier-oss-v1-0.6b` (+3.00 pt)**, and the 6.7x larger **`Qwen/Qwen3-Embedding-4B` (+1.46 pt)** while improving general multilingual and Japanese guardrails (+0.85 pt over base Harrier-0.6B).

## Key Highlights

- **Colloquial Hong Kong Cantonese & Code-Switching**: Bridges everyday Cantonese queries (for example 「邊間茶餐廳執笠」, 「整特區護照要點 book」) to formal Traditional Chinese documents, news, wikis, and English notes.
- **Zero Catastrophic Forgetting**: Trained with multilingual replay regularization on commercial-clean data so English, Mandarin, and Japanese guardrails improve rather than regress (`+2.46 pt` Cantonese-to-Japanese, `+2.44 pt` HK-mixed-to-Japanese).
- **Local-First Footprint**: ~1.19 GB in BF16, 1024-dim L2-normalized vectors (same dimensionality as `BAAI/bge-m3`), pairing cleanly with `BAAI/bge-reranker-v2-m3` in two-stage RAG or AI agent memory pipelines.
- **MIT License**: Permissive commercial and research use.

## Benchmark Results (HK-Bench v2 Locked Single-Shot Test)

| Model | Params | Overall (`public+local`, 21 tasks) | Delta vs `bge-m3` | Public (17 tasks) | Retrieval (13 tasks) | Multilingual Guardrails (8 EN/ZH/JA) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `BAAI/bge-m3` | 0.57B | 76.90 | 0.00 | 81.45 | 84.44 | 66.39 |
| `microsoft/harrier-oss-v1-0.6b` | 0.6B | 77.28 | +0.38 | 82.11 | 85.17 | 69.37 |
| `Qwen/Qwen3-Embedding-4B` | 4.0B | 78.82 | +1.92 | 83.60 | 86.97 | 72.68 |
| **`koelony/Elanus-1-Harrier-0.6B-Embedding-Cantonese-HK`** | **0.6B** | **80.28** | **+3.38** | **84.90** | **88.05** | **70.22** |

### Japanese & Cross-Lingual Guardrails

| Task | Description | `bge-m3` | `harrier-0.6b` | `Qwen3-Emb-4B` | **`Elanus-1`** |
| :--- | :--- | :---: | :---: | :---: | :---: |
| `sts_jsts_ja` | Japanese STS | 80.02 | 83.69 | 85.45 | **83.44** |
| `jagov_src` | Japanese -> Japanese Gov Docs | 70.15 | 70.37 | 72.01 | **72.14** |
| `jagov_yue` | Cantonese -> Japanese Gov Docs | 62.02 | 63.17 | 67.51 | **65.63** |
| `jagov_mix` | HK Mixed -> Japanese Gov Docs | 63.63 | 62.16 | 66.36 | **64.60** |
| **Guardrails Mean (8 tasks)** | `STS-B`, `LCQMC`, `JSTS`, `NFCorpus`, `SciFact`, `JaGov x3` | 66.39 | 69.37 | 72.68 | **70.22** |

## Important: Asymmetric Query Prompting Required

Unlike symmetric encoders such as `BAAI/bge-m3`, **Elanus-1 is an instruction-tuned asymmetric retrieval model**.

- **Queries**: Always prepend the instruction prefix (for example `prompt_name="web_search_query"`).
- **Documents / Passages**: Always embed as raw text with **no prefix**.
- **Hybrid Search (BM25 / Rerankers)**: Keep BM25 and second-stage rerankers (such as `BAAI/bge-reranker-v2-m3`) on raw query text; only the dense vector query embedding call should receive the instruction prefix.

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
