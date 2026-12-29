# LoCoMo-10 Benchmark Report

- **Dataset:** `snap-research/locomo (locomo10.json)` (10 conversations, 272 sessions, 5,882 turns, 1,986 QAs)
- **Models:** `gpt-4.1-mini` + `text-embedding-3-small` | `top_k=15`

| System | Cat 1–4 J-Acc | Cat 1–4 F1 | Multi-Hop | Temporal | Open-Dom | Single-Hop | Adversarial | Write P50 | Recall P50 | Op COGS |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| MachineDB (Hybrid HNSW+BM25) | **72.8%** | 51.9% | 41.8% | 76.9% | 43.8% | 84.9% | 60.5% | 407.9 ms | 314.4 ms | $2.2056 |
| MachineDB (Hybrid + 2-Hop) | **72.3%** | 52.1% | 43.6% | 74.8% | 38.5% | 84.9% | 62.6% | 410.4 ms | 314.0 ms | $2.1993 |
| MachineDB (BM25 Direct) | **69.3%** | 49.0% | 39.4% | 72.9% | 38.5% | 81.5% | 63.0% | 86.6 ms | 9.5 ms | $2.0144 |
| pgvector RAG (Plain) | **72.0%** | 50.7% | 44.0% | 75.1% | 40.6% | 83.8% | 63.5% | 553.8 ms | 330.6 ms | $1.8376 |
| Mem0 (infer=True) | **63.9%** | 39.9% | 47.2% | 54.5% | 33.3% | 76.6% | 83.4% | 12809.4 ms | 2789.5 ms | $1.9538 |
