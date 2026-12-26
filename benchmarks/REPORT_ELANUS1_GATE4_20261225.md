# HK-Bench v2 (AMEND1) Gate 4 Evaluation Report: Elanus-1

- **Model**: `koelony/Elanus-1-Harrier-0.6B-Embedding-Cantonese-HK` (candidate `arm12_5_step208`)
- **Base Model**: `microsoft/harrier-oss-v1-0.6b` (Qwen3-0.6B backbone, 1024-dim, BF16 `1,136.9 MiB` / `1.19 GB` decimal)
- **Context Window**: Native `max_position_embeddings = 32,768`; bundled `sentence_bert_config.json` defaults to **`4,096` tokens** (max evaluated length in Class G; override via `model.max_seq_length` at inference if needed)
- **Model `model.safetensors` SHA-256**: `b4629a0e1d9cc0a02d4c928691716a7e0e4071135a712b0994785e0973775051`
- **Gate 4 Completion (UTC)**: `2026-12-25T10:36:28Z`

## Evaluation Protocol Clarifications

- **Single-Shot Clarification**: The frozen HK-Bench v2 (AMEND1) test split was evaluated earlier (2026-11-21) for the static baselines (BAAI/bge-m3, microsoft/harrier-oss-v1-0.6b, Qwen/Qwen3-Embedding-4B) and an earlier candidate (A2-ck1000-a050). Elanus-1 itself was tuned and selected strictly on *_dev splits and evaluated once (single-shot per candidate checkpoint) on the frozen test split on 2026-12-25.
- **Prompting Protocol**: Identical evaluation code and splits across all models, applying each model's official prompting protocol: identical Harrier/Qwen3 asymmetric query instructions for microsoft/harrier-oss-v1-0.6b, Qwen/Qwen3-Embedding-4B, and Elanus-1; no instruction prefix for symmetric BAAI/bge-m3.
- **Non-QPR-1 (`Classes A-G`, 18 tasks) Composition**: All 21 tasks minus the 3 private `QPR-1` tasks (Class H), comprising **10 strict public benchmark tasks**, **7 locally collected public-web HK tasks** (YouTube, OpenRice, RTHK, YueWiki), and **1 local ASR multi-hypothesis task**. Both the 18-task Non-QPR-1 score and the **10-task Strict Public-Only** score are reported below.
- **Upstream `SIB200Classification.v3` Defect Handling**: Upstream MTEB flags SIB200Classification.v3 as having dataset/label issues. Because HK-Bench v2 (AMEND1) locked its 21-task protocol prior to candidate evaluation, it was retained unmodified across all models at its pre-registered 1/60 (1.67%) weight (shared with SIB200ClusteringS2S as a single FLORES-family unit). The 20-task sensitivity score excluding SIB200Classification.v3 is reported alongside the primary 21-task score; rankings and margins are unchanged.
- **Guardrails Summary**: Across all 8 English, Mandarin, and Japanese guardrails (`split_v1 == 1`), `Elanus-1` improves on average over base `harrier-oss-v1-0.6b` (**+0.85 pt**, `69.37 -> 70.22`), with all 3 Japanese gov-doc retrieval tasks rising (`+1.77` to `+2.46 pt`) and small dips on STS/SciFact including `-0.25 pt` on Japanese STS (`sts_jsts_ja`: `83.69 -> 83.44`). `Qwen/Qwen3-Embedding-4B` leads the 8-task guardrail mean at **72.68**.

*Note*: All deltas below are computed from 4-decimal full precision before 2-decimal rounding (exact 4-decimal values are recorded in [`RESULTS_ELANUS1_GATE4_20261225.json`](RESULTS_ELANUS1_GATE4_20261225.json)).

## 1. Overall & Scope Comparison

Bold marks the highest score in each row across all four models.

| Scope / Track | Tasks | Raw Weight | `BAAI/bge-m3` | `harrier-0.6b` | `Qwen3-Emb-4B` | `Elanus-1` | Delta vs `bge-m3` | Delta vs `harrier-0.6b` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Overall (public+local, 21 tasks) | 21 | 100.00% | 76.90 | 77.28 | 78.82 | **80.28** | +3.38 | +3.00 |
| Non-QPR-1 (Classes A-G, 18 tasks) | 18 | 90.00% | 81.45 | 82.11 | 83.60 | **84.90** | +3.45 | +2.79 |
| Strict Public-Only (10 tasks) | 10 | 31.67% | 77.97 | 79.55 | 79.32 | **81.13** | +3.16 | +1.58 |
| Excl. SIB200Classification.v3 (20 tasks) | 20 | 98.33% | 77.82 | 78.18 | 79.76 | **81.19** | +3.38 | +3.01 |
| Retrieval (13 tasks) | 13 | 78.33% | 84.44 | 85.17 | 86.97 | **88.05** | +3.61 | +2.88 |
| Retrieval + QPR-1 (16 tasks) | 16 | 88.33% | 78.96 | 79.36 | 81.17 | **82.47** | +3.51 | +3.11 |
| Multilingual Guardrails Mean (8 EN/ZH/JA tasks, split_v1 == 1) | 8 | Equal (8) | 66.39 | 69.37 | **72.68** | 70.22 | +3.83 | +0.85 |

## 2. Per-Class Breakdown (Classes A-H)

Bold marks the highest score in each row across all four models.

| Class | Focus | Weight | `BAAI/bge-m3` | `harrier-0.6b` | `Qwen3-Emb-4B` | `Elanus-1` | Delta vs `harrier-0.6b` |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| A | Colloquial HK YouTube & Local Food Reviews | 25.0% | 79.78 | 78.04 | **83.31** | 83.02 | +4.97 |
| B | HK News (RTHK) Title & Blind Retrieval | 15.0% | 86.44 | 86.20 | 85.63 | **89.25** | +3.05 |
| C | YueWiki QA & Traditional Chinese QA (DRCD) | 10.0% | 89.43 | 91.92 | 91.68 | **92.16** | +0.24 |
| D | Cross-Register Cantonese & HK-English Mixed Queries -> Formal Docs | 15.0% | 83.95 | 86.33 | 87.19 | **87.87** | +1.55 |
| E | Cantonese / Chinese / Multilingual Bitext Mining | 10.0% | 98.92 | 98.36 | 98.17 | **99.28** | +0.92 |
| F | Classification, Clustering & ASR Multi-Hypothesis | 10.0% | 54.12 | 54.60 | 53.45 | **57.53** | +2.92 |
| G | Long-Document HK Transcript Retrieval (4,096 tokens) | 5.0% | 71.11 | 80.50 | 83.25 | **83.81** | +3.32 |
| H | Private Real-World Query-Passage Retrieval (QPR-1) | 10.0% | 35.99 | 33.81 | 35.81 | **38.72** | +4.91 |

## 3. All 21 Per-Task Scores (`nDCG@10` / `MTEB Main` x 100)

Bold marks the highest score in each row across all four models.

| Code | Task | Weight | Scope | `BAAI/bge-m3` | `harrier-0.6b` | `Qwen3-Emb-4B` | `Elanus-1` | Delta vs `harrier-0.6b` |
| :---: | :--- | :---: | :--- | :---: | :---: | :---: | :---: | :---: |
| A1 | `yt_title2transcript_test` | 12.50% | `local` | 67.81 | 67.37 | **72.35** | 71.42 | +4.05 |
| A2 | `foodie_blind_test` | 12.50% | `local` | 91.75 | 88.72 | 94.27 | **94.62** | +5.89 |
| B1 | `rthk_title2body_test` | 7.50% | `local` | 84.83 | 83.94 | 82.48 | **87.51** | +3.56 |
| B2 | `rthk_blind2body_test` | 7.50% | `local` | 88.05 | 88.46 | 88.78 | **91.00** | +2.54 |
| C1 | `yuewiki_qa_test` | 5.00% | `local` | 93.55 | 94.66 | 94.40 | **94.95** | +0.29 |
| C2 | `drcd_src` | 5.00% | `public` | 85.30 | 89.18 | 88.96 | **89.37** | +0.19 |
| D1 | `rthk_yue2body_test` | 5.00% | `local` | 85.74 | 85.76 | **87.68** | 87.28 | +1.52 |
| D3 | `drcd_yue` | 5.00% | `public` | 83.92 | 87.04 | 86.90 | **88.59** | +1.55 |
| D4 | `drcd_mix` | 5.00% | `public` | 82.18 | 86.19 | 86.98 | **87.76** | +1.57 |
| E1 | `yue_zh_bitext_yue2zh_test` | 2.50% | `public` | 99.27 | 97.04 | 95.62 | **99.33** | +2.29 |
| E2 | `yue_zh_bitext_zh2yue_test` | 2.50% | `public` | 99.15 | 98.31 | 98.65 | **99.46** | +1.16 |
| E3 | `FloresBitextMining` | 2.50% | `public` | 99.88 | **99.97** | **99.97** | **99.97** | +0.00 |
| E4 | `NTREXBitextMining` | 2.50% | `public` | 97.39 | 98.12 | **98.46** | 98.34 | +0.23 |
| F1 | `asr_multihyp_test` | 3.33% | `private_local` | 95.54 | 96.81 | 95.60 | **98.26** | +1.46 |
| F2 | `YueOpenriceReviewClassification.v2` | 3.33% | `public` | 35.91 | 35.49 | **38.77** | 35.73 | +0.24 |
| F3a | `SIB200Classification.v3` | 1.67% | `public` | 22.96 | 24.49 | 23.47 | **26.53** | +2.04 |
| F3b | `SIB200ClusteringS2S` | 1.67% | `public` | 38.82 | 38.53 | 28.48 | **50.63** | +12.10 |
| G1 | `yt_long_title2transcript_test` | 5.00% | `local` | 71.11 | 80.50 | 83.25 | **83.81** | +3.32 |
| H1 | `qpr1_T1` | 4.00% | `private_local` | **25.75** | 20.20 | 19.86 | 23.22 | +3.02 |
| H2 | `qpr1_T2` | 4.00% | `private_local` | 41.48 | 44.47 | **48.68** | 47.58 | +3.11 |
| H3 | `qpr1_T3` | 2.00% | `private_local` | 45.49 | 39.70 | 41.95 | **52.00** | +12.30 |

## 4. Multilingual & Japanese Guardrails (All 8 Tasks, `split_v1 == 1`)

Bold marks the highest score in each row across all four models.

| Task | Description | Metric | `BAAI/bge-m3` | `harrier-0.6b` | `Qwen3-Emb-4B` | `Elanus-1` | Delta vs `harrier-0.6b` |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| `sts_stsb_en` | English STS-B | `spearman` | 85.16 | 88.98 | **93.43** | 88.71 | -0.27 |
| `sts_lcqmc_zh` | Chinese LCQMC STS | `spearman` | 77.13 | 74.45 | **80.40** | 74.10 | -0.35 |
| `sts_jsts_ja` | Japanese JSTS | `spearman` | 80.02 | 83.69 | **85.45** | 83.44 | -0.25 |
| `gen_nfcorpus_en` | English NFCorpus Retrieval | `ndcg10` | 30.18 | 36.29 | **39.19** | 37.56 | +1.26 |
| `gen_scifact_en` | English SciFact Retrieval | `ndcg10` | 62.83 | 75.88 | **77.07** | 75.61 | -0.28 |
| `jagov_src` | Japanese -> Japanese Gov Docs | `ndcg10` | 70.15 | 70.37 | 72.01 | **72.14** | +1.77 |
| `jagov_yue` | Cantonese -> Japanese Gov Docs | `ndcg10` | 62.02 | 63.17 | **67.51** | 65.63 | +2.47 |
| `jagov_mix` | HK Mixed -> Japanese Gov Docs | `ndcg10` | 63.63 | 62.16 | **66.36** | 64.60 | +2.44 |
| **Guardrails Mean (8 tasks)** | Equal-weight mean of all 8 EN/ZH/JA guardrails | mean | 66.39 | 69.37 | **72.68** | 70.22 | +0.85 |

## 5. Gate 4 Component Artifact Provenance (SHA-256)

The raw per-task files aren't published. Their hashes are listed for reference.

| Component File | Bytes | SHA-256 |
| :--- | ---: | :--- |
| `sessionc_arm12_5_step208_short_test.json` | 101,457 | `2e153a4c60825e9105fe1f9ab28b2e08848eef63ad1f324d3dd7a8f3ceddfad1` |
| `sessionc_arm12_5_step208_guardrails.json` | 19,228 | `78f5cbe5ca5808ea509162df28739f18c6ac3f31079c2a22f1755919923d7808` |
| `sessionc_arm12_5_step208_mteb_yue.json` | 7,754 | `ede6de2fbbbbd2c8813177ed4d680d299b3b9674c168af1df7d311049504e651` |
| `sessionc_arm12_5_step208_ytlong_test.json` | 12,565 | `49096acc1026c221f194e3053f48819f923f4428e5491ea656cf5f28a4c0be09` |
| `sessionc_arm12_5_step208_qpr1.json` | 1,251 | `327fd646b586cc19dd4f01fc02f93bb274539d042f45e60e1243715d571a8332` |

- Source model weights (`model.safetensors`, `1,192,133,232` bytes / `1,136.9 MiB`): `b4629a0e1d9cc0a02d4c928691716a7e0e4071135a712b0994785e0973775051`
