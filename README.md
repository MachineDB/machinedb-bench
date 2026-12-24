# machinedb-bench

Reproducible comparative benchmark harness for **MachineDB** (`MachineDB/machinedb` + `MachineDB/machinedb-agent`), covering both **Phase 1 (1K–100K governance, episode scaling, and parallel HNSW)** and **Phase 2 (Enterprise Agent governance, LongMemEval accuracy, and wire-metered LLM COGS)**.

## What It Benchmarks

### Phase 1 — Storage, Governance & 1K–100K Scaling (`run_phase1.py`, `run_scale_sweep.py`)
Compares **MachineDB** (encrypted Fjall LSM + Tantivy BM25 + pure-Rust HNSW + `receipts-v3.log`) under equal `F_FULLFSYNC` durability against:
1. **`postgres_governed`** — PostgreSQL 18 + `pgvector` HNSW + GIN `tsvector` + application-layer governance (AES-256-GCM payloads, bitemporal claims, CoW branches, purge certificates, instruction quarantine)
2. **`postgres_naive`** — Standard PostgreSQL 18 + `pgvector` RAG table
3. **`sqlite_fts_vec`** — SQLite (WAL, `synchronous=FULL`) + FTS5 BM25 + `sqlite-vec`

Measures:
- **9/9 Governance & Failure-Mode Gauntlet:** physical purge scrubbing (0 disk leaks), anti-resurrection backup replay, bitemporal supersession, copy-on-write branch isolation, prompt-injection quarantine, and encryption at rest
- **1K → 10K → 100K Episode Scaling:** batch-100 ingest throughput, single-write latency, warm recall P50/P95, 16-worker concurrent QPS, cold reopen, incremental purge latency, RSS, and disk footprint
- **1K → 100K × 768d Vector Crossover:** pure-Rust parallel HNSW vs. PostgreSQL `pgvector` HNSW (`m=16, ef=64`) vs. `sqlite-vec`

### Phase 2 — AI Memory Wrappers, LongMemEval & Wire-Metered COGS (`run_phase2.py`)
Compares **MachineDB** (`BM25 Direct`, `Hybrid HNSW+BM25`, `Hybrid + Extractor`) against **Mem0** (`infer=True` / `infer=False`), **Graphiti (Zep TKG)**, and **pgvector RAG** using an in-process wire-metered OpenRouter proxy (`MeteredOpenRouterProxy`) so every hidden write-path LLM and embedding call is accounted for:
- **Track 2A (Enterprise Governance):** 16 multi-turn scenarios across Policy Supersession, GDPR Purge, Prompt Injection, and Speculative Branch Isolation
- **Track 2B (LongMemEval):** Stratified 40-question or full 500-question `longmemeval_oracle.json` evaluation with distractor sessions and wire-metered `$ / 1,000 turns` COGS (excluding judge calls)

## Quick Start

### 1. Prerequisites
- Sibling checkouts of `MachineDB/machinedb` and `MachineDB/machinedb-agent` (or set `MACHINEDB_REPO`, `MACHINEDB_AGENT_REPO`, `MACHINEDB_AGENT_BIN`)
- Build `machinedb-agent` in release mode:
  ```bash
  cargo build --release --locked --manifest-path ../machinedb-agent/Cargo.toml --bin machinedb-agent
  ```
- Python 3.11+ and PostgreSQL 18 with `pgvector` (for PostgreSQL baselines)

### 2. Install Python Environment
```bash
python3 -m venv .venv
.venv/bin/pip install -e .
# Optional (for Phase 2 AI memory wrappers):
.venv/bin/pip install -e ".[phase2]"
```

### 3. Run Phase 1 & 100K Scale Sweep
```bash
# Governance gauntlet + 1K baseline
.venv/bin/python run_phase1.py --records 1000 --queries 100 --out-dir results-phase1

# 1K -> 10K -> 100K scaling & 768d HNSW crossover
.venv/bin/python run_scale_sweep.py --scales 1000,10000,100000 --out-dir results-scale
```

### 4. Run Phase 2 (Enterprise Governance + LongMemEval)
```bash
# Download LongMemEval dataset (500 questions)
.venv/bin/python scripts/download_longmemeval.py

# Fast smoke test (4 enterprise + 4 LongMemEval)
.venv/bin/python run_phase2.py --secret-file /path/to/openrouter.key --smoke --out results-smoke

# Standard 40Q stratified run
.venv/bin/python run_phase2.py --secret-file /path/to/openrouter.key --per-category 10 --out results-phase2

# Full 500Q LongMemEval run (e.g., MachineDB + pgvector RAG)
.venv/bin/python run_phase2.py \
  --secret-file /path/to/openrouter.key \
  --full-longmemeval \
  --enterprise-limit 0 \
  --systems machinedb_direct,machinedb_hybrid,pgvector_rag \
  --out results-longmemeval-500
```

## Published Reference Results
Verified reference runs (`machinedb@0ae08944`, `machinedb-agent@dcd067a9`, Apple M2 Ultra 24c / 64 GiB) are archived under [`published-results/`](./published-results/) and summarized on [machinedb.ai/benchmarks](https://machinedb.ai/benchmarks).

## License
Apache-2.0 — see [LICENSE](./LICENSE).
