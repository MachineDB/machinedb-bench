# MemoryAgentBench (ICLR 2026) Benchmark Report

- **Dataset:** `ai-hyz/MemoryAgentBench (ICLR 2026)` (30 docs, 54,649 chunks, 1,771 deterministic QAs)
- **Models:** `gpt-4.1-mini` + `text-embedding-3-small` | `top_k=15`

| System | Macro (4C) | Micro (1,771Q) | CR | AR | TTL | LRU | Write Batch-128 P50 | Write P95 | Recall P50 | Op COGS |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| MachineDB (Hybrid + 2-Hop) | **71.3%** | 67.6% (1198) | 51.4% | 85.5% | 79.2% | 69.0% | 1445.0 ms | 2592.9 ms | 331.5 ms | $1.8385 |
| MachineDB (Hybrid HNSW+BM25) | **70.2%** | 67.6% (1198) | 51.8% | 84.2% | 80.2% | 64.8% | 1412.8 ms | 2488.5 ms | 319.2 ms | $1.8519 |
| MachineDB (BM25 Direct) | **66.4%** | 64.3% (1139) | 50.9% | 80.8% | 73.2% | 60.6% | 84.1 ms | 1385.4 ms | 9.7 ms | $1.7131 |
| pgvector RAG (Plain) | **67.5%** | 63.6% (1127) | 44.4% | 82.8% | 79.2% | 63.4% | 5920.7 ms | 7470.0 ms | 349.9 ms | $1.5954 |
