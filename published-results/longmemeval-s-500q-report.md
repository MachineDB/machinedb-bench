# LongMemEval-S (~115K-Token Haystack) Benchmark Report

- **Timestamp:** `2026-12-28T19:46:12.315718+00:00`
- **Questions:** `500` | **Sessions:** `23,867` | **Turns:** `246,738`
- **Models:** LLM=`gpt-4.1-mini`, Embeddings=`text-embedding-3-small` | `top_k=15`, `max_chars=16000`, `max_item_chars=2400`

## Headline Summary (All 7 LongMemEval-S Categories + Latency + Wire-Metered COGS)

| System | Overall Acc | SS-User | SS-Asst | SS-Pref | Know-Upd | Temporal | Multi-Sess | Abstention | KU Stale | Write P50 | Recall P50 | Op COGS ($) | $/1M Turns |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| MachineDB (BM25 Direct) | **62.2%** (311/500) | 85.9% | 94.6% | 26.7% | 80.6% | 55.9% | 38.0% | 66.7% | 11.1% | 70.5 ms | 13.3 ms | $0.7593 | $0.00 |
| MachineDB (Hybrid HNSW+BM25) | **70.0%** (350/500) | 95.3% | 96.4% | 40.0% | 88.9% | 59.8% | 48.8% | 80.0% | 6.9% | 397.9 ms | 617.6 ms | $1.8836 | $4.53 |
| pgvector RAG (Plain) | **69.2%** (346/500) | 96.9% | 98.2% | 26.7% | 86.1% | 59.8% | 50.4% | 73.3% | 12.5% | 757.4 ms | 430.2 ms | $1.8612 | $4.53 |

## Wire-Metered Cost Breakdown (Operational vs Excluded Judge)

| System | Write LLM ($) | Write Embed ($) | Read Embed ($) | Answer LLM ($) | Operational Total ($) | Excluded Judge ($) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| MachineDB (BM25 Direct) | $0.0000 | $0.0000 | $0.0000 | $0.7593 | **$0.7593** | $0.0749 |
| MachineDB (Hybrid HNSW+BM25) | $0.0000 | $1.1189 | $0.0002 | $0.7644 | **$1.8836** | $0.0751 |
| pgvector RAG (Plain) | $0.0000 | $1.1189 | $0.0002 | $0.7421 | **$1.8612** | $0.0752 |
