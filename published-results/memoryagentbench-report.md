# MemoryAgentBench (ICLR 2026) Benchmark Report

- **Timestamp:** `2026-12-28T20:59:49.844648+00:00`
- **Documents:** `30` | **Ingested Episodes/Chunks:** `54,649` | **Total QAs:** `1,771`
- **Models:** LLM=`gpt-4.1-mini`, Embeddings=`text-embedding-3-small` | `top_k=15`, `max_chars=14000` | **Scoring:** 100% Deterministic Official Metrics (`$0.00` Judge)

## Headline Summary (All 4 Official Competencies + Latency + Wire-Metered COGS)

| System | Macro Avg (4 Comp) | Micro Avg | Conflict Res (CR) | Accurate Retr (AR) | Test-Time Learn (TTL) | Long-Range (LRU) | Write Batch P50 | Recall P50 | Embed Cost | Op COGS ($) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| MachineDB (BM25 Direct) | **66.0%** | 64.4% (1141/1771) | 50.1% | 81.0% | 75.0% | 57.7% | 97.0 ms | 9.7 ms | $0.0000 | $1.7108 |
| MachineDB (Hybrid HNSW+BM25) | **69.5%** | 67.1% (1189/1771) | 51.6% | 84.0% | 79.0% | 63.4% | 1508.5 ms | 346.0 ms | $0.0921 | $1.8471 |
| pgvector RAG (Plain) | **67.5%** | 63.6% (1127/1771) | 44.4% | 82.8% | 79.2% | 63.4% | 5920.7 ms | 349.9 ms | $0.0921 | $1.5954 |

## Per-Source Breakdown

| Source | Competency | QAs | MachineDB (BM25 Direct) | MachineDB (Hybrid HNSW+BM25) | pgvector RAG (Plain) |
| --- | --- | ---: | ---: | ---: | ---: |
| `factconsolidation_mh_262k` | CR | 100 | 5.0% | 5.0% | 6.0% |
| `factconsolidation_mh_32k` | CR | 100 | 12.0% | 11.0% | 11.0% |
| `factconsolidation_mh_64k` | CR | 100 | 12.0% | 13.0% | 11.0% |
| `factconsolidation_mh_6k` | CR | 100 | 20.0% | 30.0% | 22.0% |
| `factconsolidation_sh_262k` | CR | 100 | 80.0% | 77.0% | 57.0% |
| `factconsolidation_sh_32k` | CR | 100 | 86.0% | 90.0% | 84.0% |
| `factconsolidation_sh_64k` | CR | 100 | 95.0% | 94.0% | 79.0% |
| `factconsolidation_sh_6k` | CR | 100 | 91.0% | 93.0% | 85.0% |
| `eventqa_65536` | AR | 200 | 81.5% | 84.5% | 85.5% |
| `ruler_qa1_197K` | AR | 100 | 91.0% | 92.0% | 86.0% |
| `ruler_qa2_421K` | AR | 100 | 70.0% | 75.0% | 74.0% |
| `icl_banking77_5900shot_balance` | TTL | 100 | 89.0% | 95.0% | 94.0% |
| `icl_clinic150_7050shot_balance` | TTL | 100 | 90.0% | 93.0% | 92.0% |
| `icl_nlu_8296shot_balance` | TTL | 100 | 85.0% | 87.0% | 89.0% |
| `icl_trec_coarse_6600shot_balance` | TTL | 100 | 69.0% | 77.0% | 78.0% |
| `icl_trec_fine_6400shot_balance` | TTL | 100 | 42.0% | 43.0% | 43.0% |
| `detective_qa` | LRU | 71 | 57.7% | 63.4% | 63.4% |
