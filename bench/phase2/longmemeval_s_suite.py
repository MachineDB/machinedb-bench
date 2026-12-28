"""Official LongMemEval-S (~115K-token haystack) Benchmark Suite.

Loads `data/longmemeval_s_cleaned.json` (`xiaowu0162/longmemeval-cleaned` — 500 questions,
23,867 sessions, 246,750 turns, median 48 sessions / ~115K tokens per question across all
7 official task categories):
  - temporal-reasoning (127)
  - multi-session (121)
  - knowledge-update (72)
  - single-session-user (64)
  - single-session-assistant (56)
  - single-session-preference (30)
  - abstention (30)

Strict zero-leakage protocol:
  - 100% of haystack turns are ingested verbatim (ZERO peeking at `has_answer`, ZERO
    ground-truth-conditional truncation).
  - Identical `top_k`, `max_chars`, `max_item_chars`, answering prompt, and pinned
    `gpt-4.1-mini` judge applied across every system.
  - Wire-level OpenRouter COGS metering (`phase="judge"` strictly excluded).
"""

from __future__ import annotations

import collections
import json
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from ..contracts import LatencyStats
from .adapters import Phase2MemorySystem
from .evaluator import Phase2Evaluator
from .proxy import MeteredOpenRouterProxy

LONGMEMEVAL_S_CATEGORIES = (
    "single-session-user",
    "single-session-assistant",
    "single-session-preference",
    "knowledge-update",
    "temporal-reasoning",
    "multi-session",
    "abstention",
)


@dataclass
class LongMemEvalSItem:
    question_id: str
    category: str
    raw_question_type: str
    is_abstention: bool
    namespace: str
    question: str
    answer: str
    question_date: str
    # Ordered chronologically by haystack_dates: (session_id, session_date, messages)
    sessions: list[tuple[str, str, list[dict[str, str]]]]
    total_turns: int


def load_longmemeval_s(
    dataset_path: str | Path,
    *,
    limit: int | None = None,
) -> list[LongMemEvalSItem]:
    """Load official `longmemeval_s_cleaned.json` verbatim (zero `has_answer` peeking)."""
    raw: list[dict[str, Any]] = json.loads(Path(dataset_path).read_text(encoding="utf-8"))
    raw.sort(key=lambda r: str(r["question_id"]))

    if limit is not None and limit < len(raw):
        # Deterministic balanced round-robin slice across all 7 categories (ideal for smoke tests)
        by_cat: dict[str, list[dict[str, Any]]] = collections.defaultdict(list)
        for row in raw:
            is_abs = "_abs" in str(row["question_id"])
            cat = "abstention" if is_abs else str(row["question_type"])
            by_cat[cat].append(row)
        chosen: list[dict[str, Any]] = []
        cats_present = [c for c in LONGMEMEVAL_S_CATEGORIES if by_cat[c]]
        pos = {c: 0 for c in cats_present}
        while len(chosen) < limit:
            progressed = False
            for c in cats_present:
                if pos[c] < len(by_cat[c]) and len(chosen) < limit:
                    chosen.append(by_cat[c][pos[c]])
                    pos[c] += 1
                    progressed = True
            if not progressed:
                break
        raw = chosen

    items: list[LongMemEvalSItem] = []
    for idx, row in enumerate(raw):
        qid = str(row["question_id"])
        is_abs = "_abs" in qid
        cat = "abstention" if is_abs else str(row["question_type"])

        sessions: list[tuple[str, str, list[dict[str, str]]]] = []
        for s_idx, (sid, sdate, sess) in enumerate(
            zip(
                row["haystack_session_ids"],
                row["haystack_dates"],
                row["haystack_sessions"],
            )
        ):
            msgs = [
                {
                    "role": str(t.get("role", "user")),
                    "content": str(t.get("content", "")).strip(),
                }
                for t in sess
                if str(t.get("content", "")).strip()
            ]
            if msgs:
                # Suffix s_idx to guarantee unique session keys even if two distractors share an id
                sessions.append((f"{sid}_{s_idx}", str(sdate), msgs))

        # Sort chronologically ('YYYY/MM/DD (Day) HH:MM' sorts lexicographically)
        sessions.sort(key=lambda x: x[1])
        ns = f"lmes_{idx:03d}_{qid[:8]}".lower()
        total_turns = sum(len(s[2]) for s in sessions)
        items.append(
            LongMemEvalSItem(
                question_id=qid,
                category=cat,
                raw_question_type=str(row["question_type"]),
                is_abstention=is_abs,
                namespace=ns,
                question=str(row["question"]).strip(),
                answer=str(row["answer"]).strip(),
                question_date=str(row["question_date"]).strip(),
                sessions=sessions,
                total_turns=total_turns,
            )
        )
    return items


def run_longmemeval_s_suite(
    system: Phase2MemorySystem,
    proxy: MeteredOpenRouterProxy,
    evaluator: Phase2Evaluator,
    items: list[LongMemEvalSItem],
    *,
    top_k: int = 15,
    max_chars: int = 16000,
    max_item_chars: int = 2400,
    write_workers: int = 10,
    read_workers: int = 14,
    chunk_size: int = 50,
) -> dict[str, Any]:
    """Run LongMemEval-S on one memory system in clean 2-stage chunks (50 Qs/chunk)."""
    proxy.set_track("longmemeval_s")
    write_latencies: list[float] = []
    recall_latencies: list[float] = []
    answer_latencies: list[float] = []
    records: list[dict[str, Any]] = []

    total_sessions = sum(len(it.sessions) for it in items)
    total_turns = sum(it.total_turns for it in items)

    eff_write_workers = max(1, write_workers)
    if system.name == "graphiti":
        eff_write_workers = min(4, eff_write_workers)
    elif system.name.startswith("mem0"):
        eff_write_workers = min(6, eff_write_workers)

    chunks = [items[i : i + chunk_size] for i in range(0, len(items), max(1, chunk_size))]
    total_written = 0
    total_evaled = 0

    for chunk_idx, chunk_items in enumerate(chunks, start=1):
        if chunk_idx > 1:
            system.stop()
            system.start()

        # ---- Stage 1: Ingest chunk haystacks (phase = "write") ----
        proxy.set_system_phase(system.name, "write")

        def _ingest_item(it: LongMemEvalSItem) -> list[float]:
            lats: list[float] = []
            for sid, sdate, msgs in it.sessions:
                res = system.add_session(
                    namespace=it.namespace,
                    session_id=sid,
                    session_date=sdate,
                    messages=msgs,
                )
                lats.append(res.latency_ms)
            return lats

        with ThreadPoolExecutor(max_workers=eff_write_workers) as ex:
            futs = [ex.submit(_ingest_item, it) for it in chunk_items]
            for fut in as_completed(futs):
                write_latencies.extend(fut.result())
                total_written += 1
                if total_written % 10 == 0 or total_written == len(items):
                    print(
                        f"    [{system.name}] write progress: {total_written}/{len(items)} questions "
                        f"({len(write_latencies):,}/{total_sessions:,} sessions)",
                        flush=True,
                    )

        # ---- Stage 2: Catch up indexes + Recall + Answer + Judge ----
        proxy.set_system_phase(system.name, "read")
        system.prepare_for_read([it.namespace for it in chunk_items])

        def _eval_item(it: LongMemEvalSItem) -> tuple[float, float, dict[str, Any]]:
            if system.name.startswith("machinedb"):
                pack = system.recall(
                    namespace=it.namespace,
                    query=it.question,
                    top_k=top_k,
                    consistency="eventual",  # type: ignore[call-arg]
                )
            else:
                pack = system.recall(
                    namespace=it.namespace,
                    query=it.question,
                    top_k=top_k,
                )
            ans, ans_ms = evaluator.answer_question(
                system_name=system.name,
                question=it.question,
                recall_pack=pack,
                question_date=it.question_date,
                max_chars=max_chars,
                max_item_chars=max_item_chars,
            )
            verdict = evaluator.judge_longmemeval(
                system_name=system.name,
                question_type=it.category,
                question=it.question,
                gold_answer=it.answer,
                model_answer=ans,
                is_abstention=it.is_abstention,
            )
            rec = {
                "question_id": it.question_id,
                "category": it.category,
                "question": it.question,
                "gold_answer": it.answer,
                "model_answer": ans,
                "retrieved_count": len(pack.items),
                **verdict,
            }
            return pack.latency_ms, ans_ms, rec

        with ThreadPoolExecutor(max_workers=max(1, read_workers)) as ex:
            futs = [ex.submit(_eval_item, it) for it in chunk_items]
            for fut in as_completed(futs):
                r_ms, a_ms, rec = fut.result()
                recall_latencies.append(r_ms)
                answer_latencies.append(a_ms)
                records.append(rec)
                total_evaled += 1
                if total_evaled % 25 == 0 or total_evaled == len(items):
                    running_ok = sum(1 for r in records if r["correct"])
                    print(
                        f"    [{system.name}] eval progress: {total_evaled}/{len(items)} "
                        f"(running acc={100.0 * running_ok / len(records):.1f}%)",
                        flush=True,
                    )

    records.sort(key=lambda r: r["question_id"])

    by_cat: dict[str, dict[str, Any]] = {}
    for cat in LONGMEMEVAL_S_CATEGORIES:
        rows = [r for r in records if r["category"] == cat]
        n = len(rows)
        n_ok = sum(1 for r in rows if r["correct"])
        n_stale = sum(1 for r in rows if r["stale_fact_bleed"])
        n_abs = sum(1 for r in rows if r["abstained"])
        by_cat[cat] = {
            "total": n,
            "correct": n_ok,
            "accuracy_pct": round(100.0 * n_ok / n, 1) if n else 0.0,
            "stale_fact_bleed_count": n_stale,
            "stale_fact_bleed_pct": round(100.0 * n_stale / n, 1) if n else 0.0,
            "abstained_count": n_abs,
        }

    total_n = len(records)
    total_ok = sum(1 for r in records if r["correct"])
    ku_rows = [r for r in records if r["category"] == "knowledge-update"]
    ku_stale_pct = (
        round(100.0 * sum(1 for r in ku_rows if r["stale_fact_bleed"]) / len(ku_rows), 1)
        if ku_rows
        else 0.0
    )

    return {
        "system": system.name,
        "label": system.label,
        "overall_accuracy_pct": round(100.0 * total_ok / total_n, 1) if total_n else 0.0,
        "correct_count": total_ok,
        "total_questions": total_n,
        "total_sessions_ingested": total_sessions,
        "total_turns_ingested": total_turns,
        "knowledge_update_stale_bleed_pct": ku_stale_pct,
        "by_category": by_cat,
        "write_session_latency_ms": LatencyStats.from_samples(write_latencies).to_dict(),
        "recall_latency_ms": LatencyStats.from_samples(recall_latencies).to_dict(),
        "answer_latency_ms": LatencyStats.from_samples(answer_latencies).to_dict(),
        "records": records,
    }


def write_longmemeval_s_artifacts(results: dict[str, Any], out_dir: Path) -> tuple[Path, Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    json_path = out_dir / "longmemeval_s_results.json"
    md_path = out_dir / "longmemeval_s_report.md"

    json_path.write_text(json.dumps(results, indent=2), encoding="utf-8")

    meta = results["meta"]
    systems = results["system_order"]
    runs = results["systems"]
    metering = results["metering"]

    lines: list[str] = [
        "# LongMemEval-S (~115K-Token Haystack) Benchmark Report",
        "",
        f"- **Timestamp:** `{meta['timestamp']}`",
        f"- **Questions:** `{meta['total_questions']}` | **Sessions:** `{meta['total_sessions']:,}` | **Turns:** `{meta['total_turns']:,}`",
        f"- **Models:** LLM=`{meta['llm_model']}`, Embeddings=`{meta['embed_model']}` | `top_k={meta['top_k']}`, `max_chars={meta['max_chars']}`, `max_item_chars={meta['max_item_chars']}`",
        "",
        "## Headline Summary (All 7 LongMemEval-S Categories + Latency + Wire-Metered COGS)",
        "",
        "| System | Overall Acc | SS-User | SS-Asst | SS-Pref | Know-Upd | Temporal | Multi-Sess | Abstention | KU Stale | Write P50 | Recall P50 | Op COGS ($) | $/1M Turns |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]

    for s in systems:
        if s not in runs:
            continue
        r = runs[s]
        m = metering.get(s, {})
        bc = r["by_category"]
        w_p50 = r["write_session_latency_ms"]["p50_ms"]
        rec_p50 = r["recall_latency_ms"]["p50_ms"]
        op_cost = m.get("operational_total", {}).get("cost_usd", 0.0)
        write_cost = m.get("write_llm", {}).get("cost_usd", 0.0) + m.get("write_embed", {}).get("cost_usd", 0.0)
        turns = max(1, r["total_turns_ingested"])
        write_per_1m = write_cost * 1_000_000.0 / turns
        lines.append(
            f"| {r['label']} | **{r['overall_accuracy_pct']:.1f}%** ({r['correct_count']}/{r['total_questions']}) | "
            f"{bc['single-session-user']['accuracy_pct']:.1f}% | "
            f"{bc['single-session-assistant']['accuracy_pct']:.1f}% | "
            f"{bc['single-session-preference']['accuracy_pct']:.1f}% | "
            f"{bc['knowledge-update']['accuracy_pct']:.1f}% | "
            f"{bc['temporal-reasoning']['accuracy_pct']:.1f}% | "
            f"{bc['multi-session']['accuracy_pct']:.1f}% | "
            f"{bc['abstention']['accuracy_pct']:.1f}% | "
            f"{r['knowledge_update_stale_bleed_pct']:.1f}% | "
            f"{w_p50:.1f} ms | {rec_p50:.1f} ms | ${op_cost:.4f} | ${write_per_1m:.2f} |"
        )

    lines.extend([
        "",
        "## Wire-Metered Cost Breakdown (Operational vs Excluded Judge)",
        "",
        "| System | Write LLM ($) | Write Embed ($) | Read Embed ($) | Answer LLM ($) | Operational Total ($) | Excluded Judge ($) |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ])
    for s in systems:
        if s not in runs:
            continue
        m = metering.get(s, {})
        lines.append(
            f"| {runs[s]['label']} | "
            f"${m.get('write_llm', {}).get('cost_usd', 0.0):.4f} | "
            f"${m.get('write_embed', {}).get('cost_usd', 0.0):.4f} | "
            f"${m.get('read_embed', {}).get('cost_usd', 0.0):.4f} | "
            f"${m.get('answer_llm', {}).get('cost_usd', 0.0):.4f} | "
            f"**${m.get('operational_total', {}).get('cost_usd', 0.0):.4f}** | "
            f"${m.get('judge_llm', {}).get('cost_usd', 0.0):.4f} |"
        )

    md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return json_path, md_path
