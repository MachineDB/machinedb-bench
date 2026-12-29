#!/usr/bin/env python3
"""Official MemoryAgentBench (ICLR 2026) benchmark runner across all 4 competencies."""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

os.environ["MEM0_TELEMETRY"] = "false"
os.environ["GRAPHITI_TELEMETRY_ENABLED"] = "false"
os.environ["POSTHOG_DISABLED"] = "true"

from bench.phase2.adapters import (
    EMBED_MODEL,
    LLM_MODEL,
    MachineDbDirectMultiHopSystem,
    MachineDbDirectSystem,
    MachineDbHybridMultiHopSystem,
    MachineDbHybridSystem,
    PgVectorRagSystem,
    Phase2MemorySystem,
)
from bench.phase2.evaluator import Phase2Evaluator
from bench.phase2.memoryagentbench_suite import (
    load_memoryagentbench,
    run_memoryagentbench_suite,
    write_memoryagentbench_artifacts,
)
from bench.phase2.proxy import MeteredOpenRouterProxy

ALL_SYSTEMS = [
    "machinedb_direct",
    "machinedb_direct_mh",
    "machinedb_hybrid",
    "machinedb_hybrid_mh",
    "pgvector_rag",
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
    if name == "pgvector_rag":
        return PgVectorRagSystem(proxy)
    raise ValueError(f"Unknown system: {name}")


def main() -> int:
    parser = argparse.ArgumentParser(description="Run Official MemoryAgentBench (ICLR 2026) Benchmark Suite")
    parser.add_argument("--secret-file", required=True, help="Path to file containing OpenRouter API key")
    parser.add_argument("--data-dir", default="data/memoryagentbench", help="Directory containing Parquet splits")
    parser.add_argument("--out", default="results-memoryagentbench", help="Output directory")
    parser.add_argument("--systems", default=DEFAULT_SYSTEMS, help="Comma-separated systems to run")
    parser.add_argument("--eventqa-per-doc", type=int, default=40, help="QAs per eventqa_65536 doc (x5 docs)")
    parser.add_argument("--qa-per-doc-cap", type=int, default=None, help="Optional cap on QAs per doc (for smoke tests)")
    parser.add_argument("--top-k", type=int, default=15, help="Retrieved chunks per query")
    parser.add_argument("--max-chars", type=int, default=14000, help="Shared character budget for recalled context")
    parser.add_argument("--max-item-chars", type=int, default=2200, help="Per-item cap")
    parser.add_argument("--write-workers", type=int, default=4, help="Concurrent document ingestion workers")
    parser.add_argument("--read-workers", type=int, default=14, help="Concurrent QA workers")
    parser.add_argument("--resume", action="store_true", help="Resume from completed systems in <out>")
    parser.add_argument("--smoke", action="store_true", help="Fast smoke test (3 QAs/doc across 4 competencies)")
    args = parser.parse_args()

    if args.smoke:
        if args.qa_per_doc_cap is None:
            args.qa_per_doc_cap = 3
        args.eventqa_per_doc = min(args.eventqa_per_doc, 3)

    selected_systems = [s.strip() for s in args.systems.split(",") if s.strip()]
    for s in selected_systems:
        if s not in ALL_SYSTEMS:
            print(f"ERROR: unknown system '{s}'. Valid: {ALL_SYSTEMS}", file=sys.stderr)
            return 2

    docs = load_memoryagentbench(
        args.data_dir,
        eventqa_per_doc=args.eventqa_per_doc,
        qa_per_doc_cap=args.qa_per_doc_cap,
    )
    if args.smoke:
        # Keep only 1 doc per competency for a 30-second smoke test
        kept = []
        seen_c = set()
        for d in docs:
            if d.competency not in seen_c:
                seen_c.add(d.competency)
                kept.append(d)
        docs = kept

    all_scopes = [d.namespace for d in docs]
    total_chunks = sum(len(d.chunks) for d in docs)
    total_qas = sum(len(d.questions) for d in docs)

    print(
        f"MemoryAgentBench: {len(selected_systems)} systems | {len(docs)} docs | "
        f"{total_chunks:,} chunks | {total_qas:,} QAs | top_k={args.top_k}",
        flush=True,
    )

    proxy = MeteredOpenRouterProxy.from_secret_file(args.secret_file)
    proxy.start()
    evaluator = Phase2Evaluator(proxy)

    results: dict[str, Any] = {
        "meta": {
            "benchmark": "MemoryAgentBench",
            "dataset": "ai-hyz/MemoryAgentBench (ICLR 2026)",
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "llm_model": LLM_MODEL,
            "embed_model": EMBED_MODEL,
            "total_docs": len(docs),
            "total_chunks": total_chunks,
            "total_questions": total_qas,
            "top_k": args.top_k,
            "max_chars": args.max_chars,
            "max_item_chars": args.max_item_chars,
            "smoke": args.smoke,
        },
        "system_order": selected_systems,
        "systems": {},
        "metering": {},
    }

    out_dir = Path(args.out)
    existing_json = out_dir / "memoryagentbench_results.json"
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
            print(f"\n=== Running MemoryAgentBench system: {sys_name} ===", flush=True)
            sys_t0 = time.perf_counter()
            sys_inst = _make_system(sys_name, proxy, all_scopes)
            sys_inst.start()
            try:
                res = run_memoryagentbench_suite(
                    sys_inst,
                    proxy,
                    evaluator,
                    docs,
                    top_k=args.top_k,
                    max_chars=args.max_chars,
                    max_item_chars=args.max_item_chars,
                    write_workers=args.write_workers,
                    read_workers=args.read_workers,
                )
                results["systems"][sys_name] = res
                bc = res["by_competency"]
                print(
                    f"  [MemoryAgentBench] {sys_name}: Macro={res['macro_accuracy_pct']:.1f}% "
                    f"Micro={res['micro_accuracy_pct']:.1f}% | "
                    f"CR={bc.get('Conflict_Resolution', {}).get('accuracy_pct', 0):.1f}% "
                    f"AR={bc.get('Accurate_Retrieval', {}).get('accuracy_pct', 0):.1f}% "
                    f"TTL={bc.get('Test_Time_Learning', {}).get('accuracy_pct', 0):.1f}% "
                    f"LRU={bc.get('Long_Range_Understanding', {}).get('accuracy_pct', 0):.1f}% | "
                    f"RecallP50={res['recall_latency_ms']['p50_ms']:.1f}ms",
                    flush=True,
                )
            finally:
                sys_inst.stop()

            merged_metering = dict(prior_metering)
            merged_metering.update(proxy.snapshot_summary(track="memoryagentbench"))
            results["metering"] = merged_metering
            write_memoryagentbench_artifacts(results, out_dir)
            print(f"=== Finished {sys_name} in {time.perf_counter() - sys_t0:.1f}s ===", flush=True)
    finally:
        evaluator.close()
        proxy.stop()

    json_path, md_path = write_memoryagentbench_artifacts(results, out_dir)
    total_op = sum(v.get("operational_total", {}).get("cost_usd", 0.0) for v in results["metering"].values())
    print(
        f"\nMemoryAgentBench complete in {time.perf_counter() - t_all:.1f}s | "
        f"Total operational spend: ${total_op:.4f} (Judge: $0.0000 deterministic)",
        flush=True,
    )
    print(f"  JSON:   {json_path.resolve()}", flush=True)
    print(f"  Report: {md_path.resolve()}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
