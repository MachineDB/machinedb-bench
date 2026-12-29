#!/usr/bin/env python3
"""LoCoMo-10 public AI memory benchmark runner (MachineDB vs pgvector RAG vs Mem0)."""

from __future__ import annotations

import argparse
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
from bench.phase2.locomo_suite import (
    load_locomo,
    run_locomo_suite,
    write_locomo_artifacts,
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

DEFAULT_SYSTEMS = "machinedb_direct,machinedb_hybrid,pgvector_rag,mem0_infer"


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
        return Mem0System(proxy, infer=True, num_shards=5)
    if name == "mem0_raw":
        return Mem0System(proxy, infer=False, num_shards=5)
    if name == "graphiti":
        return GraphitiSystem(proxy)
    if name == "pgvector_rag":
        return PgVectorRagSystem(proxy)
    raise ValueError(f"Unknown system: {name}")


def main() -> int:
    parser = argparse.ArgumentParser(description="Run LoCoMo-10 AI Memory Benchmark Suite")
    parser.add_argument("--secret-file", required=True, help="Path to file containing OpenRouter API key")
    parser.add_argument("--dataset", default="data/locomo10.json", help="Path to locomo10.json")
    parser.add_argument("--out", default="results-locomo", help="Output directory")
    parser.add_argument("--systems", default=DEFAULT_SYSTEMS, help="Comma-separated systems to run")
    parser.add_argument("--conversations", type=int, default=None, help="Limit number of conversations (default: all 10)")
    parser.add_argument("--qa-per-conv", type=int, default=None, help="Limit QAs per conversation (balanced across categories)")
    parser.add_argument("--skip-adversarial", action="store_true", help="Exclude Category 5 adversarial QAs")
    parser.add_argument("--top-k", type=int, default=15, help="Retrieved memories/chunks per query (same for all systems)")
    parser.add_argument("--max-chars", type=int, default=12000, help="Shared character budget for recalled context")
    parser.add_argument("--write-workers", type=int, default=5, help="Concurrent conversation ingestion workers")
    parser.add_argument("--read-workers", type=int, default=12, help="Concurrent QA recall+answer+judge workers")
    parser.add_argument("--smoke", action="store_true", help="Fast smoke test (1 conversation, 25 balanced QAs)")
    args = parser.parse_args()

    if args.smoke:
        if args.conversations is None:
            args.conversations = 1
        if args.qa_per_conv is None:
            args.qa_per_conv = 25

    selected_systems = [s.strip() for s in args.systems.split(",") if s.strip()]
    for s in selected_systems:
        if s not in ALL_SYSTEMS:
            print(f"ERROR: unknown system '{s}'. Valid: {ALL_SYSTEMS}", file=sys.stderr)
            return 2

    conversations = load_locomo(
        args.dataset,
        max_conversations=args.conversations,
        qa_per_conv=args.qa_per_conv,
        include_adversarial=not args.skip_adversarial,
    )
    all_scopes = [c.namespace for c in conversations]
    total_sessions = sum(len(c.sessions) for c in conversations)
    total_turns = sum(c.total_turns for c in conversations)
    all_qas = [qa for c in conversations for qa in c.qas]
    cat1_4_count = sum(1 for q in all_qas if q.category_id in (1, 2, 3, 4))
    cat5_count = sum(1 for q in all_qas if q.category_id == 5)

    print(
        f"LoCoMo-10 Benchmark: {len(selected_systems)} systems | "
        f"{len(conversations)} conversations | {total_sessions} sessions | {total_turns} turns | "
        f"{len(all_qas)} QAs (Cat1-4={cat1_4_count}, Cat5={cat5_count}) | top_k={args.top_k}",
        flush=True,
    )

    proxy = MeteredOpenRouterProxy.from_secret_file(args.secret_file)
    proxy.start()
    evaluator = Phase2Evaluator(proxy)

    results: dict[str, Any] = {
        "meta": {
            "benchmark": "LoCoMo-10",
            "dataset": "snap-research/locomo (locomo10.json)",
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "llm_model": LLM_MODEL,
            "embed_model": EMBED_MODEL,
            "conversations": len(conversations),
            "total_sessions": total_sessions,
            "total_turns": total_turns,
            "total_questions": len(all_qas),
            "cat1_4_questions": cat1_4_count,
            "cat5_questions": cat5_count,
            "top_k": args.top_k,
            "max_chars": args.max_chars,
            "smoke": args.smoke,
        },
        "system_order": selected_systems,
        "systems": {},
        "metering": {},
    }

    out_dir = Path(args.out)
    t_all = time.perf_counter()

    try:
        for sys_name in selected_systems:
            print(f"\n=== Running LoCoMo system: {sys_name} ===", flush=True)
            sys_t0 = time.perf_counter()
            sys_inst = _make_system(sys_name, proxy, all_scopes)
            sys_inst.start()
            try:
                res = run_locomo_suite(
                    sys_inst,
                    proxy,
                    evaluator,
                    conversations,
                    top_k=args.top_k,
                    max_chars=args.max_chars,
                    write_workers=args.write_workers,
                    read_workers=args.read_workers,
                )
                results["systems"][sys_name] = res
                print(
                    f"  [LoCoMo] {sys_name}: Cat1-4 J={res['overall_cat1_4_judge_accuracy_pct']:.1f}% "
                    f"F1={res['overall_cat1_4_f1_pct']:.1f}% | "
                    f"Cat5 Adv={res['cat5_adversarial_judge_accuracy_pct']:.1f}% | "
                    f"WriteP50={res['write_session_latency_ms']['p50_ms']:.1f}ms "
                    f"RecallP50={res['recall_latency_ms']['p50_ms']:.1f}ms",
                    flush=True,
                )
            finally:
                sys_inst.stop()

            # Checkpoint after every system
            results["metering"] = proxy.snapshot_summary(track="locomo")
            write_locomo_artifacts(results, out_dir)
            print(f"=== Finished {sys_name} in {time.perf_counter() - sys_t0:.1f}s ===", flush=True)
    finally:
        evaluator.close()
        proxy.stop()

    json_path, md_path = write_locomo_artifacts(results, out_dir)
    total_op = sum(v.get("operational_total", {}).get("cost_usd", 0.0) for v in results["metering"].values())
    total_judge = sum(v.get("judge_llm", {}).get("cost_usd", 0.0) for v in results["metering"].values())
    print(
        f"\nLoCoMo-10 complete in {time.perf_counter() - t_all:.1f}s | "
        f"Operational spend: ${total_op:.4f} | Judge spend: ${total_judge:.4f} | "
        f"Total: ${total_op + total_judge:.4f}",
        flush=True,
    )
    print(f"  JSON:   {json_path.resolve()}", flush=True)
    print(f"  Report: {md_path.resolve()}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
