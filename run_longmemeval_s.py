#!/usr/bin/env python3
"""Official LongMemEval-S (~115K-token haystack, 500Q) benchmark runner."""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

# Silence telemetry before importing vendor SDKs
os.environ["MEM0_TELEMETRY"] = "false"
os.environ["GRAPHITI_TELEMETRY_ENABLED"] = "false"
os.environ["POSTHOG_DISABLED"] = "true"

from bench.phase2.adapters import (
    EMBED_MODEL,
    LLM_MODEL,
    GraphitiSystem,
    MachineDbDirectMultiHopSystem,
    MachineDbDirectSystem,
    MachineDbExtractorSystem,
    MachineDbHybridMultiHopSystem,
    MachineDbHybridSystem,
    Mem0System,
    PgVectorRagSystem,
    Phase2MemorySystem,
)
from bench.phase2.evaluator import Phase2Evaluator
from bench.phase2.longmemeval_s_suite import (
    load_longmemeval_s,
    run_longmemeval_s_suite,
    write_longmemeval_s_artifacts,
)
from bench.phase2.proxy import MeteredOpenRouterProxy

ALL_SYSTEMS = [
    "machinedb_direct",
    "machinedb_direct_mh",
    "machinedb_hybrid",
    "machinedb_hybrid_mh",
    "machinedb_extractor",
    "pgvector_rag",
    "mem0_infer",
    "mem0_raw",
    "graphiti",
]

DEFAULT_SYSTEMS = "machinedb_direct,machinedb_hybrid,pgvector_rag"


def _make_system(
    name: str,
    proxy: MeteredOpenRouterProxy,
    all_scopes: list[str],
) -> Phase2MemorySystem:
    if name == "machinedb_direct":
        return MachineDbDirectSystem(proxy, scopes=all_scopes)
    if name == "machinedb_direct_mh":
        return MachineDbDirectMultiHopSystem(proxy, scopes=all_scopes)
    if name == "machinedb_hybrid":
        return MachineDbHybridSystem(proxy, scopes=all_scopes)
    if name == "machinedb_hybrid_mh":
        return MachineDbHybridMultiHopSystem(proxy, scopes=all_scopes)
    if name == "machinedb_extractor":
        return MachineDbExtractorSystem(proxy, scopes=all_scopes)
    if name == "mem0_infer":
        return Mem0System(proxy, infer=True, num_shards=6)
    if name == "mem0_raw":
        return Mem0System(proxy, infer=False, num_shards=6)
    if name == "graphiti":
        return GraphitiSystem(proxy)
    if name == "pgvector_rag":
        return PgVectorRagSystem(proxy)
    raise ValueError(f"Unknown system: {name}")


def main() -> int:
    parser = argparse.ArgumentParser(description="Run Official LongMemEval-S (~115K-token) Benchmark Suite")
    parser.add_argument("--secret-file", required=True, help="Path to file containing OpenRouter API key")
    parser.add_argument("--dataset", default="data/longmemeval_s_cleaned.json", help="Path to longmemeval_s_cleaned.json")
    parser.add_argument("--out", default="results-longmemeval-s", help="Output directory")
    parser.add_argument("--systems", default=DEFAULT_SYSTEMS, help="Comma-separated systems to run")
    parser.add_argument("--limit", type=int, default=None, help="Optional balanced limit across all 7 categories")
    parser.add_argument("--top-k", type=int, default=15, help="Retrieved chunks per query (identical across systems)")
    parser.add_argument("--max-chars", type=int, default=16000, help="Shared character budget for recalled context")
    parser.add_argument("--max-item-chars", type=int, default=2400, help="Per-item cap so one long essay cannot starve top-k")
    parser.add_argument("--write-workers", type=int, default=10, help="Concurrent question ingestion workers")
    parser.add_argument("--read-workers", type=int, default=14, help="Concurrent QA recall+answer+judge workers")
    parser.add_argument("--chunk-size", type=int, default=50, help="Questions per clean storage rotation chunk")
    parser.add_argument("--resume", action="store_true", help="Keep already-completed systems in <out>/longmemeval_s_results.json and run only remaining systems")
    parser.add_argument("--smoke", action="store_true", help="Fast smoke test (7 balanced questions, 1 per category)")
    args = parser.parse_args()

    if args.smoke and args.limit is None:
        args.limit = 7

    selected_systems = [s.strip() for s in args.systems.split(",") if s.strip()]
    for s in selected_systems:
        if s not in ALL_SYSTEMS:
            print(f"ERROR: unknown system '{s}'. Valid: {ALL_SYSTEMS}", file=sys.stderr)
            return 2

    items = load_longmemeval_s(args.dataset, limit=args.limit)
    all_scopes = [it.namespace for it in items]
    total_sessions = sum(len(it.sessions) for it in items)
    total_turns = sum(it.total_turns for it in items)

    print(
        f"LongMemEval-S Benchmark: {len(selected_systems)} systems | "
        f"{len(items)} questions | {total_sessions:,} sessions | {total_turns:,} turns | "
        f"top_k={args.top_k} | max_chars={args.max_chars}",
        flush=True,
    )

    proxy = MeteredOpenRouterProxy.from_secret_file(args.secret_file)
    proxy.start()
    evaluator = Phase2Evaluator(proxy)

    results: dict[str, Any] = {
        "meta": {
            "benchmark": "LongMemEval-S",
            "dataset": "xiaowu0162/longmemeval-cleaned (longmemeval_s_cleaned.json)",
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "llm_model": LLM_MODEL,
            "embed_model": EMBED_MODEL,
            "total_questions": len(items),
            "total_sessions": total_sessions,
            "total_turns": total_turns,
            "top_k": args.top_k,
            "max_chars": args.max_chars,
            "max_item_chars": args.max_item_chars,
            "chunk_size": args.chunk_size,
            "smoke": args.smoke,
        },
        "system_order": selected_systems,
        "systems": {},
        "metering": {},
    }

    out_dir = Path(args.out)
    existing_json = out_dir / "longmemeval_s_results.json"
    prior_systems: dict[str, Any] = {}
    prior_metering: dict[str, Any] = {}
    if args.resume and existing_json.exists():
        prev = json.loads(existing_json.read_text(encoding="utf-8"))
        prior_systems = dict(prev.get("systems") or {})
        prior_metering = dict(prev.get("metering") or {})
        results["systems"].update(prior_systems)
        results["metering"].update(prior_metering)
        print(f"Resuming from checkpoint: already completed {sorted(prior_systems.keys())}", flush=True)

    t_all = time.perf_counter()

    try:
        for sys_name in selected_systems:
            if sys_name in prior_systems:
                print(f"\n=== Skipping already-completed system: {sys_name} ===", flush=True)
                continue
            print(f"\n=== Running LongMemEval-S system: {sys_name} ===", flush=True)
            sys_t0 = time.perf_counter()
            sys_inst = _make_system(sys_name, proxy, all_scopes)
            sys_inst.start()
            try:
                res = run_longmemeval_s_suite(
                    sys_inst,
                    proxy,
                    evaluator,
                    items,
                    top_k=args.top_k,
                    max_chars=args.max_chars,
                    max_item_chars=args.max_item_chars,
                    write_workers=args.write_workers,
                    read_workers=args.read_workers,
                    chunk_size=args.chunk_size,
                )
                results["systems"][sys_name] = res
                print(
                    f"  [LongMemEval-S] {sys_name}: Acc={res['overall_accuracy_pct']:.1f}% "
                    f"({res['correct_count']}/{res['total_questions']}) | "
                    f"KU-Stale={res['knowledge_update_stale_bleed_pct']:.1f}% | "
                    f"WriteP50={res['write_session_latency_ms']['p50_ms']:.1f}ms "
                    f"RecallP50={res['recall_latency_ms']['p50_ms']:.1f}ms",
                    flush=True,
                )
            finally:
                sys_inst.stop()

            merged_metering = dict(prior_metering)
            merged_metering.update(proxy.snapshot_summary(track="longmemeval_s"))
            results["metering"] = merged_metering
            write_longmemeval_s_artifacts(results, out_dir)
            print(f"=== Finished {sys_name} in {time.perf_counter() - sys_t0:.1f}s ===", flush=True)
    finally:
        evaluator.close()
        proxy.stop()

    json_path, md_path = write_longmemeval_s_artifacts(results, out_dir)
    total_op = sum(v.get("operational_total", {}).get("cost_usd", 0.0) for v in results["metering"].values())
    total_judge = sum(v.get("judge_llm", {}).get("cost_usd", 0.0) for v in results["metering"].values())
    print(
        f"\nLongMemEval-S complete in {time.perf_counter() - t_all:.1f}s | "
        f"Operational spend: ${total_op:.4f} | Judge spend: ${total_judge:.4f} | "
        f"Total: ${total_op + total_judge:.4f}",
        flush=True,
    )
    print(f"  JSON:   {json_path.resolve()}", flush=True)
    print(f"  Report: {md_path.resolve()}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
