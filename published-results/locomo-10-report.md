# LoCoMo-10 Benchmark Report

- **Timestamp:** `2026-12-28T16:59:19.155285+00:00`
- **Conversations:** `10` | **Sessions:** `272` | **Turns:** `5882`
- **Questions:** `1986` (Cat 1-4: `1540`, Cat 5 Adversarial: `446`)
- **Models:** LLM=`gpt-4.1-mini`, Embeddings=`text-embedding-3-small` | `top_k=15`, `max_chars=12000`

## Headline Summary (Categories 1-4 Leaderboard + Category 5 Adversarial + COGS)

| System | Cat 1-4 J-Acc | Cat 1-4 F1 | Multi-Hop (C1) | Temporal (C2) | Open-Domain (C3) | Single-Hop (C4) | Adversarial (C5) | Write P50 | Recall P50 | Write LLM Calls | Op COGS ($) | $/1k Turns |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| MachineDB (BM25 Direct) | **67.4%** | 47.7% | 37.2% | 73.2% | 37.5% | 78.7% | 63.0% | 99.0 ms | 9.5 ms | 0 | $2.0291 | $0.3450 |
| MachineDB (Hybrid HNSW+BM25) | **71.0%** | 50.4% | 42.6% | 76.3% | 40.6% | 81.9% | 60.3% | 439.1 ms | 346.8 ms | 0 | $2.2046 | $0.3748 |
| pgvector RAG (Plain) | **72.0%** | 50.7% | 44.0% | 75.1% | 40.6% | 83.8% | 63.5% | 553.8 ms | 330.6 ms | 0 | $1.8376 | $0.3124 |
| Mem0 (infer=True) | **63.9%** | 39.9% | 47.2% | 54.5% | 33.3% | 76.6% | 83.4% | 12809.4 ms | 2789.5 ms | 272 | $1.9538 | $0.3322 |

## Wire-Metered Cost Breakdown (Operational vs Excluded Judge)

| System | Write LLM ($) | Write Embed ($) | Read Embed ($) | Answer LLM ($) | Operational Total ($) | Excluded Judge ($) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| MachineDB (BM25 Direct) | $0.0000 | $0.0000 | $0.0000 | $2.0291 | **$2.0291** | $0.2706 |
| MachineDB (Hybrid HNSW+BM25) | $0.0000 | $0.0060 | $0.0005 | $2.1981 | **$2.2046** | $0.2705 |
| pgvector RAG (Plain) | $0.0000 | $0.0060 | $0.0005 | $1.8312 | **$1.8376** | $0.2701 |
| Mem0 (infer=True) | $0.6656 | $0.0056 | $0.0005 | $1.2821 | **$1.9538** | $0.2734 |
