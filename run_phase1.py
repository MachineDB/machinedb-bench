#!/usr/bin/env python3
"""Run the full Phase 1 MachineDB comparative benchmark suite."""

from __future__ import annotations

import argparse
import datetime as dt
import os
import platform
import subprocess
import sys
from pathlib import Path
from typing import Any

import psutil

from bench.adapters import (
    MachineDbHttpAdapter,
    PostgresGovernedAdapter,
    PostgresNaiveAdapter,
    SqliteFtsVecAdapter,
)
from bench.report import write_all_reports
from bench.suites.diy_tax import compute_diy_tax
from bench.suites.governance import run_governance_gauntlet
from bench.suites.scaling import run_scaling_suite, run_vector_crossover_benchmark
from bench.workloads import DEFAULT_SEED


def _git_head(repo: str) -> str:
    try:
        return subprocess.check_output(["git", "-C", repo, "rev-parse", "HEAD"], text=True).strip()
    except Exception:
        return "unknown"


def _cpu_brand() -> str:
    try:
        return subprocess.check_output(["sysctl", "-n", "machdep.cpu.brand_string"], text=True).strip()
    except Exception:
        return platform.processor() or "unknown"


def main() -> int:
    parser = argparse.ArgumentParser(description="Run MachineDB Phase 1 comparative benchmarks.")
    parser.add_argument("--records", type=int, default=1000, help="Number of episodes in Pillar 2 scaling run")
    parser.add_argument("--queries", type=int, default=100, help="Number of recall queries")
    parser.add_argument("--payload-bytes", type=int, default=512, help="Episode payload size in bytes")
    parser.add_argument("--workers", type=int, default=8, help="Concurrent reader workers")
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED, help="Deterministic RNG seed")
    parser.add_argument("--skip-vector", action="store_true", help="Skip vector crossover sub-benchmark")
    parser.add_argument("--out-dir", type=str, default="results", help="Output directory for JSON/MD/HTML reports")
    args = parser.parse_args()

    repo_root = Path(__file__).resolve().parent
    out_dir = (repo_root / args.out_dir).resolve()

    meta = {
        "timestamp_utc": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "os": f"{platform.system()} {platform.release()} ({platform.machine()})",
        "cpu": _cpu_brand(),
        "cpu_cores": os.cpu_count() or 0,
        "ram_gib": round(psutil.virtual_memory().total / (1024**3), 1),
        "machinedb_commit": _git_head(
            os.environ.get("MACHINEDB_REPO", str(repo_root.parent / "machinedb"))
        ),
        "machinedb_agent_commit": _git_head(
            os.environ.get("MACHINEDB_AGENT_REPO", str(repo_root.parent / "machinedb-agent"))
        ),
        "seed": args.seed,
        "records": args.records,
        "queries": args.queries,
        "payload_bytes": args.payload_bytes,
        "workers": args.workers,
    }

    factories = [
        ("machinedb", lambda: MachineDbHttpAdapter()),
        ("postgres_governed", lambda: PostgresGovernedAdapter()),
        ("postgres_naive", lambda: PostgresNaiveAdapter()),
        ("sqlite_fts_vec", lambda: SqliteFtsVecAdapter()),
    ]

    governance_results: dict[str, list[dict[str, Any]]] = {}
    scaling_results: dict[str, dict[str, Any]] = {}

    print("==> [Pillar 1] Running Governance & Failure-Mode Gauntlet...")
    for name, factory in factories:
        print(f"    -> {name} ...", flush=True)
        backend = factory()
        backend.start()
        try:
            checks = run_governance_gauntlet(backend)
            governance_results[name] = [c.to_dict() for c in checks]
            passed = sum(1 for c in checks if c.passed)
            print(f"       {name}: {passed}/{len(checks)} passed", flush=True)
            for c in checks:
                print(f"         [{c.score}] {c.check_id}: {c.summary}", flush=True)
        finally:
            backend.stop()

    print(f"\n==> [Pillar 2] Running Systems Performance & Scaling Ladder ({args.records} records, {args.queries} queries)...")
    for name, factory in factories:
        print(f"    -> {name} ...", flush=True)
        backend = factory()
        backend.start()
        try:
            res = run_scaling_suite(
                backend,
                num_records=args.records,
                num_queries=args.queries,
                concurrent_workers=args.workers,
                payload_bytes=args.payload_bytes,
                seed=args.seed,
            )
            scaling_results[name] = res
            print(
                f"       {name}: ingest P50={res['durable_ingest']['p50_ms']}ms ({res['durable_ingest']['ops_per_sec']} w/s) | "
                f"recall P50={res['warm_lexical_recall']['p50_ms']}ms P95={res['warm_lexical_recall']['p95_ms']}ms "
                f"top1={res['lexical_top1_accuracy']} | conc8={res['concurrent_lexical_recall']['ops_per_sec']} QPS | "
                f"reopen={res['reopen_ms']}ms | disk={res['disk_mib']}MiB | rss={res['rss_mib']}MiB",
                flush=True,
            )
        finally:
            backend.stop()

    vector_results: list[dict[str, Any]] = []
    if not args.skip_vector:
        print("\n==> [Pillar 2b] Running Vector Search Scaling Crossover (MachineDB Exact vs pgvector HNSW vs sqlite-vec)...", flush=True)
        vector_results = run_vector_crossover_benchmark(seed=args.seed)
        for r in vector_results:
            print(
                f"       {r['vectors']:,}x{r['dim']}d: MDB exact={r['machinedb_exact_mean_ms']}ms | "
                f"pgvector HNSW={r['pgvector_hnsw_mean_ms']}ms (R@10={r['pgvector_hnsw_recall10_pct']}%) | "
                f"sqlite-vec={r['sqlite_vec_mean_ms']}ms | HNSW speedup={r['hnsw_speedup_vs_mdb_exact']}x",
                flush=True,
            )

    print("\n==> [Pillar 4] Computing DIY Engineering Tax Audit...", flush=True)
    diy_results = compute_diy_tax(
        adapters_dir=repo_root / "bench" / "adapters",
        scaling_results=scaling_results,
        governance_results=governance_results,
    )

    report = {
        "meta": meta,
        "pillar1_governance": governance_results,
        "pillar2_scaling": scaling_results,
        "pillar2_vector_crossover": vector_results,
        "pillar4_diy_tax": diy_results,
    }
    paths = write_all_reports(report, out_dir)
    print("\n==> Done! Artifacts written:")
    for k, v in paths.items():
        print(f"    {k}: {v}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
