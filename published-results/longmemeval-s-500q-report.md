# LongMemEval-S (500Q, ~115K Tokens/Q) Benchmark Report

- **Dataset:** `xiaowu0162/longmemeval-cleaned (longmemeval_s_cleaned.json)` (500 questions, 23,867 sessions, 246,738 verbatim turns)
- **Models:** `gpt-4.1-mini` + `text-embedding-3-small` | `top_k=15`

| System | Overall Acc | KU Stale Bleed | SS-User | SS-Asst | SS-Pref | Know-Upd | Temporal | Multi-Sess | Abstention | Write P50 / P95 | Recall P50 / P95 | Op COGS |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| MachineDB (Hybrid HNSW+BM25) | **69.8%** (349/500) | 11.1% | 95.3% | 94.6% | 43.3% | 86.1% | 61.4% | 49.6% | 73.3% | 382.6 / 564.5 ms | 590.5 / 853.6 ms | $1.8846 |
| MachineDB (Hybrid + 2-Hop) | **68.8%** (344/500) | 13.9% | 93.8% | 96.4% | 36.7% | 86.1% | 60.6% | 47.1% | 76.7% | 387.4 / 590.6 ms | 589.2 / 839.9 ms | $1.8843 |
| MachineDB (BM25 Direct) | **64.0%** (320/500) | 11.1% | 90.6% | 96.4% | 30.0% | 81.9% | 52.8% | 40.5% | 80.0% | 66.9 / 93.0 ms | 13.0 / 23.9 ms | $0.7565 |
| pgvector RAG (Plain) | **69.2%** (346/500) | 12.5% | 96.9% | 98.2% | 26.7% | 86.1% | 59.8% | 50.4% | 73.3% | 757.4 / 993.1 ms | 430.2 / 1160.7 ms | $1.8612 |
