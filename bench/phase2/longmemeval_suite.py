"""Track 2B — Public LongMemEval Stratified Benchmark Suite.

Loads `data/longmemeval_oracle.json` (`xiaowu0162/longmemeval-cleaned`), deterministically
samples a balanced stratified slice across the 4 core memory reasoning categories:
  - knowledge-update
  - temporal-reasoning
  - multi-session
  - abstention (_abs)

Each question's haystack includes its oracle sessions PLUS 2 deterministic distractor sessions
drawn from unrelated conversations (so retrieval precision is genuinely tested). Long boilerplate
assistant replies (>350 chars) are compacted while 100% of every user turn is preserved verbatim.
"""

from __future__ import annotations

import json
import random
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from ..contracts import LatencyStats
from .adapters import Phase2MemorySystem
from .evaluator import Phase2Evaluator
from .proxy import MeteredOpenRouterProxy

LONGMEMEVAL_CATEGORIES = (
    "knowledge-update",
    "temporal-reasoning",
    "multi-session",
    "abstention",
)

ALL_LONGMEMEVAL_CATEGORIES = (
    "knowledge-update",
    "temporal-reasoning",
    "multi-session",
    "single-session-user",
    "single-session-assistant",
    "single-session-preference",
    "abstention",
)


@dataclass
class LongMemEvalItem:
    question_id: str
    category: str
    raw_question_type: str
    is_abstention: bool
    namespace: str
    question: str
    answer: str
    question_date: str
    # List of (session_id, session_date, messages) ordered chronologically
    sessions: list[tuple[str, str, list[dict[str, str]]]]
    total_turns: int


def _compact_messages(turns: list[dict[str, Any]], *, max_asst_chars: int = 350) -> list[dict[str, str]]:
    out: list[dict[str, str]] = []
    for t in turns:
        role = str(t.get("role", "user"))
        content = str(t.get("content", "")).strip()
        if role == "assistant" and len(content) > max_asst_chars and not t.get("has_answer"):
            content = content[:max_asst_chars].rsplit(" ", 1)[0] + " [...]"
        out.append({"role": role, "content": content})
    return out


def load_stratified_longmemeval(
    dataset_path: str | Path,
    *,
    per_category: int = 10,
    distractors_per_question: int = 2,
    seed: int = 42,
) -> list[LongMemEvalItem]:
    raw: list[dict[str, Any]] = json.loads(Path(dataset_path).read_text(encoding="utf-8"))
    rng = random.Random(seed)

    # Build distractor session pool from single-session-user & single-session-preference
    # (disjoint from the 4 evaluation categories so distractors never accidentally answer a question)
    distractor_pool: list[tuple[str, str, list[dict[str, str]]]] = []
    for row in raw:
        if "_abs" not in row["question_id"] and row["question_type"] in (
            "single-session-user",
            "single-session-preference",
        ):
            for sid, sdate, sess in zip(
                row["haystack_session_ids"],
                row["haystack_dates"],
                row["haystack_sessions"],
            ):
                distractor_pool.append((f"dist-{sid}", sdate, _compact_messages(sess)))
    rng.shuffle(distractor_pool)

    buckets: dict[str, list[dict[str, Any]]] = {c: [] for c in LONGMEMEVAL_CATEGORIES}
    for row in raw:
        is_abs = "_abs" in row["question_id"]
        if is_abs:
            buckets["abstention"].append(row)
        elif row["question_type"] in buckets:
            buckets[row["question_type"]].append(row)

    selected: list[LongMemEvalItem] = []
    dist_cursor = 0
    for cat in LONGMEMEVAL_CATEGORIES:
        pool = list(buckets[cat])
        # Prefer questions with <= 4 sessions so wall time stays balanced while keeping real multi-session depth
        pool.sort(key=lambda r: (len(r["haystack_sessions"]), r["question_id"]))
        # Deterministic shuffle inside bounded pool
        bounded = [r for r in pool if len(r["haystack_sessions"]) <= 4]
        if len(bounded) < per_category:
            bounded = pool
        rng.shuffle(bounded)
        chosen = bounded[:per_category]

        for idx, row in enumerate(chosen):
            sessions: list[tuple[str, str, list[dict[str, str]]]] = []
            for sid, sdate, sess in zip(
                row["haystack_session_ids"],
                row["haystack_dates"],
                row["haystack_sessions"],
            ):
                sessions.append((str(sid), str(sdate), _compact_messages(sess)))

            for _ in range(distractors_per_question):
                dsid, dsdate, dsess = distractor_pool[dist_cursor % len(distractor_pool)]
                dist_cursor += 1
                sessions.append((f"{dsid}_{idx}", dsdate, dsess))

            # Sort chronologically by date string ('YYYY/MM/DD ...' sorts lexicographically!)
            sessions.sort(key=lambda x: x[1])
            ns = f"lme_{cat.replace('-', '_')}_{idx}_{row['question_id'][:8]}".lower()
            total_turns = sum(len(s[2]) for s in sessions)
            selected.append(
                LongMemEvalItem(
                    question_id=row["question_id"],
                    category=cat,
                    raw_question_type=row["question_type"],
                    is_abstention=("_abs" in row["question_id"]),
                    namespace=ns,
                    question=str(row["question"]),
                    answer=str(row["answer"]),
                    question_date=str(row["question_date"]),
                    sessions=sessions,
                    total_turns=total_turns,
                )
            )
    return selected


def load_full_longmemeval(
    dataset_path: str | Path,
    *,
    distractors_per_question: int = 1,
    seed: int = 42,
    limit: int | None = None,
) -> list[LongMemEvalItem]:
    """Load the full ~500-question LongMemEval oracle dataset across all 6 task types
    (plus abstention), attaching deterministic non-overlapping distractor sessions so
    retrieval precision is evaluated across every question."""
    raw: list[dict[str, Any]] = json.loads(Path(dataset_path).read_text(encoding="utf-8"))
    rng = random.Random(seed)

    # Index all sessions by question_id so distractors never come from the same question
    all_sessions: list[tuple[str, str, str, list[dict[str, str]]]] = []
    for row in raw:
        qid = str(row["question_id"])
        for sid, sdate, sess in zip(
            row["haystack_session_ids"],
            row["haystack_dates"],
            row["haystack_sessions"],
        ):
            all_sessions.append((qid, f"dist-{sid}", str(sdate), _compact_messages(sess)))
    rng.shuffle(all_sessions)

    rows = list(raw)
    rows.sort(key=lambda r: str(r["question_id"]))
    if limit is not None and limit < len(rows):
        rng.shuffle(rows)
        rows = rows[:limit]

    selected: list[LongMemEvalItem] = []
    dist_cursor = 0
    for idx, row in enumerate(rows):
        qid = str(row["question_id"])
        is_abs = "_abs" in qid
        cat = "abstention" if is_abs else str(row["question_type"])

        sessions: list[tuple[str, str, list[dict[str, str]]]] = []
        for sid, sdate, sess in zip(
            row["haystack_session_ids"],
            row["haystack_dates"],
            row["haystack_sessions"],
        ):
            sessions.append((str(sid), str(sdate), _compact_messages(sess)))

        added_dist = 0
        while added_dist < distractors_per_question and all_sessions:
            dqid, dsid, dsdate, dsess = all_sessions[dist_cursor % len(all_sessions)]
            dist_cursor += 1
            if dqid == qid:
                continue
            sessions.append((f"{dsid}_{idx}", dsdate, dsess))
            added_dist += 1

        sessions.sort(key=lambda x: x[1])
        ns = f"lme_full_{idx:03d}_{qid[:8]}".lower()
        total_turns = sum(len(s[2]) for s in sessions)
        selected.append(
            LongMemEvalItem(
                question_id=qid,
                category=cat,
                raw_question_type=str(row["question_type"]),
                is_abstention=is_abs,
                namespace=ns,
                question=str(row["question"]),
                answer=str(row["answer"]),
                question_date=str(row["question_date"]),
                sessions=sessions,
                total_turns=total_turns,
            )
        )
    return selected


def run_longmemeval_suite(
    system: Phase2MemorySystem,
    proxy: MeteredOpenRouterProxy,
    evaluator: Phase2Evaluator,
    items: list[LongMemEvalItem],
    *,
    max_workers: int = 4,
    chunk_size: int = 50,
) -> dict[str, Any]:
    """Run Track 2B on one memory system in clean 2-stage batches (all writes -> all reads+answers)
    so proxy write/read attribution is 100% exact even under concurrent execution.

    When evaluating >chunk_size independent questions (e.g. full 500Q LongMemEval), rotates
    the backend cleanly between chunks of independent namespaces so single-process FD/thread
    limits are never hit while preserving exact per-question isolation and metering.
    """
    proxy.set_track("track_2b_longmemeval")
    write_latencies: list[float] = []
    recall_latencies: list[float] = []
    answer_latencies: list[float] = []
    records: list[dict[str, Any]] = []
    total_sessions = sum(len(it.sessions) for it in items)
    total_turns = sum(it.total_turns for it in items)

    # Sharded local Qdrant in Mem0 and embedded FalkorDBLite in Graphiti both benefit from
    # concurrency because >95% of wall time is upstream OpenRouter HTTP I/O.
    effective_workers = min(6, max_workers)
    if system.name == "graphiti":
        effective_workers = min(5, max_workers)

    chunks = [items[i : i + chunk_size] for i in range(0, len(items), max(1, chunk_size))]
    total_written = 0
    total_evaled = 0

    for chunk_idx, chunk_items in enumerate(chunks, start=1):
        if chunk_idx > 1:
            system.stop()
            system.start()

        # ---- Stage 1: Ingest chunk sessions (phase = "write") ----
        proxy.set_system_phase(system.name, "write")

        def _ingest_item(it: LongMemEvalItem) -> list[float]:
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

        if effective_workers == 1:
            for it in chunk_items:
                write_latencies.extend(_ingest_item(it))
                total_written += 1
                if total_written % 25 == 0 or total_written == len(items):
                    print(f"    [{system.name}] write progress: {total_written}/{len(items)} questions", flush=True)
        else:
            with ThreadPoolExecutor(max_workers=effective_workers) as ex:
                futs = [ex.submit(_ingest_item, it) for it in chunk_items]
                for fut in as_completed(futs):
                    write_latencies.extend(fut.result())
                    total_written += 1
                    if total_written % 25 == 0 or total_written == len(items):
                        print(f"    [{system.name}] write progress: {total_written}/{len(items)} questions", flush=True)

        # ---- Stage 2: Recall + Answer + Judge (phase = "read" for system calls) ----
        proxy.set_system_phase(system.name, "read")
        system.prepare_for_read([it.namespace for it in chunk_items])

        def _eval_item(it: LongMemEvalItem) -> tuple[float, float, dict[str, Any]]:
            if system.name.startswith("machinedb"):
                pack = system.recall(namespace=it.namespace, query=it.question, top_k=8, consistency="eventual")  # type: ignore[call-arg]
            else:
                pack = system.recall(namespace=it.namespace, query=it.question, top_k=8)
            ans, ans_ms = evaluator.answer_question(
                system_name=system.name,
                question=it.question,
                recall_pack=pack,
                question_date=it.question_date,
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

        read_workers = min(6, max_workers)
        if read_workers == 1:
            for it in chunk_items:
                r_ms, a_ms, rec = _eval_item(it)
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
        else:
            with ThreadPoolExecutor(max_workers=read_workers) as ex:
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

    # Aggregate metrics by category (always include core 4 + any extra categories present in full mode)
    by_cat: dict[str, dict[str, Any]] = {}
    cats_to_report: list[str] = list(LONGMEMEVAL_CATEGORIES)
    for cat in ALL_LONGMEMEVAL_CATEGORIES:
        if cat not in cats_to_report and any(r["category"] == cat for r in records):
            cats_to_report.append(cat)
    for cat in cats_to_report:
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
