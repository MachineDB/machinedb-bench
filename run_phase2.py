#!/usr/bin/env python3
"""Phase 2 benchmark runner: AI Memory Wrappers, Enterprise Governance, LongMemEval & LLM COGS."""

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
    MachineDbDirectSystem,
    MachineDbExtractorSystem,
    MachineDbHybridSystem,
    Mem0System,
    PgVectorRagSystem,
    Phase2MemorySystem,
)
from bench.phase2.enterprise_suite import build_enterprise_scenarios, run_enterprise_suite
from bench.phase2.evaluator import Phase2Evaluator
from bench.phase2.longmemeval_suite import (
    load_full_longmemeval,
    load_stratified_longmemeval,
    run_longmemeval_suite,
)
from bench.phase2.proxy import MeteredOpenRouterProxy
from bench.phase2.report import write_phase2_artifacts

ALL_SYSTEMS = [
    "machinedb_direct",
    "machinedb_hybrid",
    "machinedb_extractor",
    "mem0_infer",
    "mem0_raw",
    "graphiti",
    "pgvector_rag",
]


def _make_system(
    name: str,
    proxy: MeteredOpenRouterProxy,
    all_scopes: list[str],
) -> Phase2MemorySystem:
    if name == "machinedb_direct":
        return MachineDbDirectSystem(proxy, scopes=all_scopes)
    if name == "machinedb_hybrid":
        return MachineDbHybridSystem(proxy, scopes=all_scopes)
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
    parser = argparse.ArgumentParser(description="Run MachineDB Phase 2 Benchmark Suite")
    parser.add_argument("--secret-file", required=True, help="Path to file containing OpenRouter API key")
    parser.add_argument("--dataset", default="data/longmemeval_oracle.json", help="Path to LongMemEval JSON")
    parser.add_argument("--out", default="results-phase2", help="Output directory")
    parser.add_argument("--systems", default=",".join(ALL_SYSTEMS), help="Comma-separated systems to run")
    parser.add_argument("--per-category", type=int, default=10, help="LongMemEval questions per category (x4)")
    parser.add_argument("--full-longmemeval", action="store_true", help="Run all 500 questions in longmemeval_oracle.json across all categories")
    parser.add_argument("--longmemeval-limit", type=int, default=None, help="Optional cap when using --full-longmemeval")
    parser.add_argument("--distractors", type=int, default=1, help="Distractor sessions per LongMemEval question")
    parser.add_argument("--enterprise-limit", type=int, default=16, help="Max Track 2A scenarios (up to 16; 0 to skip)")
    parser.add_argument("--seed", type=int, default=42, help="Deterministic sampling seed")
    parser.add_argument("--max-workers", type=int, default=6, help="Max concurrency for Track 2B")
    parser.add_argument("--smoke", action="store_true", help="Fast smoke test (4 enterprise + 4 LongMemEval)")
    args = parser.parse_args()

    if args.smoke:
        args.per_category = 1
        args.distractors = 1
        args.enterprise_limit = 4

    selected_systems = [s.strip() for s in args.systems.split(",") if s.strip()]
    for s in selected_systems:
        if s not in ALL_SYSTEMS:
            print(f"ERROR: unknown system '{s}'. Valid: {ALL_SYSTEMS}", file=sys.stderr)
            return 2

    # Build deterministic workloads
    all_enterprise = build_enterprise_scenarios()
    if args.enterprise_limit <= 0:
        enterprise_scenarios = []
    elif args.enterprise_limit < len(all_enterprise):
        # Take balanced slice across the 4 categories
        cats = ["policy_supersession", "gdpr_purge", "prompt_injection", "branch_isolation"]
        per_cat = max(1, args.enterprise_limit // 4)
        enterprise_scenarios = []
        for c in cats:
            enterprise_scenarios.extend([sc for sc in all_enterprise if sc.category == c][:per_cat])
    else:
        enterprise_scenarios = all_enterprise

    if args.full_longmemeval:
        lme_items = load_full_longmemeval(
            args.dataset,
            distractors_per_question=args.distractors,
            seed=args.seed,
            limit=args.longmemeval_limit,
        )
    else:
        lme_items = load_stratified_longmemeval(
            args.dataset,
            per_category=args.per_category,
            distractors_per_question=args.distractors,
            seed=args.seed,
        )

    all_scopes = sorted(
        set(
            [sc.namespace for sc in enterprise_scenarios]
            + [it.namespace for it in lme_items]
        )
    )

    print(
        f"Phase 2 Benchmark: {len(selected_systems)} systems | "
        f"Track 2A={len(enterprise_scenarios)} scenarios | "
        f"Track 2B={len(lme_items)} LongMemEval questions ({sum(len(i.sessions) for i in lme_items)} sessions)",
        flush=True,
    )

    proxy = MeteredOpenRouterProxy.from_secret_file(args.secret_file)
    proxy.start()
    evaluator = Phase2Evaluator(proxy)

    results: dict[str, Any] = {
        "meta": {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "llm_model": LLM_MODEL,
            "embed_model": EMBED_MODEL,
            "enterprise_scenarios": len(enterprise_scenarios),
            "longmemeval_questions": len(lme_items),
            "per_category": args.per_category,
            "distractors_per_question": args.distractors,
            "seed": args.seed,
            "smoke": args.smoke,
        },
        "system_order": selected_systems,
        "track_2a_enterprise": {},
        "track_2b_longmemeval": {},
        "metering_2a": {},
        "metering_2b": {},
    }

    out_dir = Path(args.out)
    t_all = time.perf_counter()

    try:
        for sys_name in selected_systems:
            print(f"\n=== Running system: {sys_name} ===", flush=True)
            sys_t0 = time.perf_counter()
            sys_inst = _make_system(sys_name, proxy, all_scopes)
            sys_inst.start()
            try:
                if enterprise_scenarios:
                    print(f"  [Track 2A] Enterprise Governance ({len(enterprise_scenarios)} scenarios)...", flush=True)
                    res_2a = run_enterprise_suite(sys_inst, proxy, evaluator, enterprise_scenarios)
                    results["track_2a_enterprise"][sys_name] = res_2a
                    print(
                        f"  [Track 2A] {sys_name}: Acc={res_2a['overall_accuracy_pct']:.1f}% "
                        f"Violations={res_2a['overall_violation_rate_pct']:.1f}% "
                        f"WriteP50={res_2a['write_latency_ms']['p50_ms']:.1f}ms "
                        f"RecallP50={res_2a['recall_latency_ms']['p50_ms']:.1f}ms",
                        flush=True,
                    )

                print(f"  [Track 2B] LongMemEval ({len(lme_items)} questions)...", flush=True)
                res_2b = run_longmemeval_suite(
                    sys_inst,
                    proxy,
                    evaluator,
                    lme_items,
                    max_workers=args.max_workers,
                )
                results["track_2b_longmemeval"][sys_name] = res_2b
                print(
                    f"  [Track 2B] {sys_name}: Acc={res_2b['overall_accuracy_pct']:.1f}% "
                    f"StaleBleed={res_2b['knowledge_update_stale_bleed_pct']:.0f}% "
                    f"WriteP50={res_2b['write_session_latency_ms']['p50_ms']:.1f}ms "
                    f"RecallP50={res_2b['recall_latency_ms']['p50_ms']:.1f}ms",
                    flush=True,
                )
            finally:
                sys_inst.stop()

            # Checkpoint after every system so partial results are always saved on disk
            results["metering_2a"] = proxy.snapshot_summary(track="track_2a_enterprise")
            results["metering_2b"] = proxy.snapshot_summary(track="track_2b_longmemeval")
            write_phase2_artifacts(results, out_dir)
            print(f"=== Finished {sys_name} in {time.perf_counter() - sys_t0:.1f}s ===", flush=True)
    finally:
        evaluator.close()
        proxy.stop()

    json_path, md_path, html_path = write_phase2_artifacts(results, out_dir)
    total_spend = sum(
        v.get("operational_total", {}).get("cost_usd", 0.0) + v.get("judge_llm", {}).get("cost_usd", 0.0)
        for d in (results["metering_2a"], results["metering_2b"])
        for v in d.values()
    )
    print(f"\nPhase 2 complete in {time.perf_counter() - t_all:.1f}s | Total API spend: ${total_spend:.4f}", flush=True)
    print(f"  JSON:      {json_path.resolve()}", flush=True)
    print(f"  Report:    {md_path.resolve()}", flush=True)
    print(f"  Dashboard: {html_path.resolve()}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
