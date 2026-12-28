"""Official MemoryAgentBench (`ai-hyz/MemoryAgentBench`, ICLR 2026) Benchmark Suite.

Evaluates all 4 core AI agent memory competencies with 100% deterministic official metrics
(zero LLM-judge variance, $0.00 judge spend):
  1. Conflict Resolution (`Conflict_Resolution` — 100% FULL SPLIT: all 8 docs, 800 QAs:
     `factconsolidation_sh` + `factconsolidation_mh` at 6k, 32k, 64k, 262k; official `substring_exact_match`)
  2. Accurate Retrieval (`Accurate_Retrieval` — `ruler_qa1_197K` 100Q + `ruler_qa2_421K` 100Q +
     `eventqa_65536` 5 docs x 40Q = 400 QAs; official `substring_exact_match`)
  3. Test-Time Learning (`Test_Time_Learning` — all 5 ICL classification benchmarks:
     `banking77`, `clinc150`, `nlu`, `trec_coarse`, `trec_fine` — 34,246 labeled exemplars,
     500 QAs; official numeric label `exact_match`)
  4. Long-Range Understanding (`Long_Range_Understanding` — 100% FULL `detective_qa` split:
     all 10 mystery novels, 71 multiple-choice QAs; official option letter/text match)
"""

from __future__ import annotations

import json
import re
import string
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import pyarrow.parquet as pq

from ..contracts import LatencyStats
from .adapters import Phase2MemorySystem
from .evaluator import Phase2Evaluator
from .proxy import MeteredOpenRouterProxy

COMPETENCY_ORDER = (
    "Conflict_Resolution",
    "Accurate_Retrieval",
    "Test_Time_Learning",
    "Long_Range_Understanding",
)

COMPETENCY_SHORT = {
    "Conflict_Resolution": "CR",
    "Accurate_Retrieval": "AR",
    "Test_Time_Learning": "TTL",
    "Long_Range_Understanding": "LRU",
}


@dataclass
class MABQuestion:
    qa_id: str
    competency: str
    source: str
    namespace: str
    question: str
    retrieval_query: str
    answers: list[str]


@dataclass
class MABDocument:
    doc_id: str
    competency: str
    source: str
    namespace: str
    # List of (chunk_id, iso_date, text)
    chunks: list[tuple[str, str, str]]
    questions: list[MABQuestion]


# ---------------------------------------------------------------------------
# Deterministic Official MemoryAgentBench Scoring
# ---------------------------------------------------------------------------


def _norm(s: str) -> str:
    s = str(s).lower()
    s = "".join(ch for ch in s if ch not in string.punctuation)
    s = re.sub(r"\b(a|an|the)\b", " ", s)
    return " ".join(s.split())


def score_mab_answer(competency: str, source: str, prediction: str, gold_answers: list[str]) -> bool:
    """Official deterministic scoring matching HUST-AI-HYZ/MemoryAgentBench evaluation."""
    pred = str(prediction).strip()
    if not pred or not gold_answers:
        return False

    if competency == "Test_Time_Learning":
        # Official ICL metric: exact numeric label ID match
        m_pred = re.search(r"\b(\d+)\b", pred)
        pred_num = m_pred.group(1) if m_pred else _norm(pred)
        for g in gold_answers:
            m_g = re.search(r"\b(\d+)\b", str(g))
            g_num = m_g.group(1) if m_g else _norm(str(g))
            if pred_num == g_num:
                return True
        return False

    if competency == "Long_Range_Understanding" and source == "detective_qa":
        # Multiple-choice A/B/C/D match (either leading choice letter or full option text)
        pred_norm = _norm(pred)
        m_pred = re.match(r"^\s*\(?([A-Da-d])\)?[\.\:\)\s]", pred)
        if not m_pred:
            m_pred = re.search(r"\b(?:option|answer|choice)\s+([A-Da-d])\b", pred, re.IGNORECASE)
        pred_letter = m_pred.group(1).upper() if m_pred else (pred.strip().upper() if pred.strip().upper() in ("A", "B", "C", "D") else None)
        for g in gold_answers:
            gs = str(g).strip()
            m_g = re.match(r"^\s*([A-Da-d])[\.\:\)\s]+(.*)$", gs)
            if m_g:
                g_letter = m_g.group(1).upper()
                g_text = _norm(m_g.group(2))
                if pred_letter and pred_letter == g_letter:
                    return True
                if g_text and g_text in pred_norm:
                    return True
            elif _norm(gs) in pred_norm:
                return True
        return False

    # Conflict_Resolution & Accurate_Retrieval: official substring_exact_match
    pred_norm = _norm(pred)
    for g in gold_answers:
        g_norm = _norm(str(g))
        if not g_norm:
            continue
        if g_norm in pred_norm:
            return True
    return False


# ---------------------------------------------------------------------------
# Clean, Task-Faithful Document Chunking (Identical Across All Systems)
# ---------------------------------------------------------------------------


def _synthetic_ts(idx: int) -> str:
    base = datetime(2025, 1, 1, 0, 0, tzinfo=timezone.utc)
    dt = base + timedelta(minutes=idx)
    return dt.strftime("%Y-%m-%dT%H:%M:%SZ")


def _chunk_conflict_resolution(context: str, *, facts_per_chunk: int = 5) -> list[tuple[str, str, str]]:
    """Group sequential numbered facts in exact chronological order with monotonic timestamps."""
    lines = [ln.strip() for ln in context.splitlines() if ln.strip()]
    # Drop leading header line ("Here is a list of facts:")
    if lines and lines[0].lower().startswith("here is a list of facts"):
        lines = lines[1:]
    chunks: list[tuple[str, str, str]] = []
    for i in range(0, len(lines), facts_per_chunk):
        sub = lines[i : i + facts_per_chunk]
        c_idx = len(chunks)
        chunks.append((f"cr_{c_idx:05d}", _synthetic_ts(c_idx), "\n".join(sub)))
    return chunks


def _chunk_ruler(context: str) -> list[tuple[str, str, str]]:
    """Split RULER contexts on natural `Document N:` boundaries."""
    parts = re.split(r"(?=(?:^|\n)Document \d+:)", context)
    chunks: list[tuple[str, str, str]] = []
    for raw in parts:
        txt = raw.strip()
        if not txt:
            continue
        # Sub-split unusually long documents cleanly at ~2000 chars
        for start in range(0, len(txt), 2000):
            piece = txt[start : start + 2000].strip()
            if piece:
                c_idx = len(chunks)
                chunks.append((f"doc_{c_idx:05d}", _synthetic_ts(c_idx), piece))
    return chunks


def _chunk_narrative(context: str, *, target_chars: int = 1400, overlap: int = 150) -> list[tuple[str, str, str]]:
    """Chunk long narratives (EventQA, DetectiveQA) into clean ~1,400-char windows."""
    txt = context.strip()
    chunks: list[tuple[str, str, str]] = []
    pos = 0
    n = len(txt)
    step = max(200, target_chars - overlap)
    while pos < n:
        end = min(n, pos + target_chars)
        if end < n:
            # Prefer snapping to a nearby newline or sentence boundary
            nl = txt.rfind("\n", pos + target_chars // 2, end)
            if nl > pos:
                end = nl
            else:
                sp = txt.rfind(" ", pos + target_chars // 2, end)
                if sp > pos:
                    end = sp
        piece = txt[pos:end].strip()
        if piece:
            c_idx = len(chunks)
            chunks.append((f"seg_{c_idx:05d}", _synthetic_ts(c_idx), piece))
        if end >= n:
            break
        pos = max(pos + 200, end - overlap)
    return chunks


def _chunk_icl_examples(context: str) -> list[tuple[str, str, str]]:
    """Split Test-Time Learning ICL contexts into 1 labeled exemplar per episode/row."""
    raw_items = [blk.strip() for blk in re.split(r"\n\s*\n", context) if blk.strip()]
    chunks: list[tuple[str, str, str]] = []
    for blk in raw_items:
        c_idx = len(chunks)
        chunks.append((f"ex_{c_idx:05d}", _synthetic_ts(c_idx), blk))
    return chunks


def _extract_retrieval_query(competency: str, source: str, question: str) -> str:
    """Strip embedded few-shot demo prompts so retrieval searches the actual question cleanly."""
    q = question.strip()
    if competency == "Long_Range_Understanding" and source == "detective_qa":
        marker = "Now Answer the Question:"
        if marker in q:
            q = q.split(marker, 1)[1].strip()
        if q.endswith("Output:"):
            q = q[: -len("Output:")].strip()
        return q
    if competency == "Accurate_Retrieval" and source.startswith("eventqa"):
        # Search using the occurred events (before the 5 distractor candidate list)
        marker = "Below is a list of possible subsequent events:"
        if marker in q:
            q = q.split(marker, 1)[0].strip()
        q = q.replace("These are the events that have already occurred:", "").strip()
        return q
    return q


# ---------------------------------------------------------------------------
# Dataset Loader
# ---------------------------------------------------------------------------


def load_memoryagentbench(
    data_dir: str | Path,
    *,
    eventqa_per_doc: int = 40,
    qa_per_doc_cap: int | None = None,
    competencies: list[str] | None = None,
) -> list[MABDocument]:
    """Load canonical official MemoryAgentBench documents across all 4 competencies."""
    base = Path(data_dir)
    selected_comps = competencies or list(COMPETENCY_ORDER)
    docs: list[MABDocument] = []

    for comp in selected_comps:
        p = base / f"{comp}.parquet"
        if not p.exists():
            raise FileNotFoundError(f"Missing MemoryAgentBench split: {p} (run scripts/download_memoryagentbench.py)")
        rows = pq.read_table(p).to_pylist()

        src_counters: dict[str, int] = {}
        for row in rows:
            meta = row.get("metadata") or {}
            src = str(meta.get("source") or "unknown")

            # Canonical subset selection per competency
            if comp == "Conflict_Resolution":
                # Include 100% of all 8 docs (sh & mh at 6k, 32k, 64k, 262k)
                pass
            elif comp == "Accurate_Retrieval":
                if src not in ("ruler_qa1_197K", "ruler_qa2_421K", "eventqa_65536"):
                    continue
            elif comp == "Test_Time_Learning":
                if not src.startswith("icl_"):
                    continue
            elif comp == "Long_Range_Understanding":
                if src != "detective_qa":
                    continue

            idx_in_src = src_counters.get(src, 0)
            src_counters[src] = idx_in_src + 1

            ctx = str(row.get("context") or "")
            if comp == "Conflict_Resolution":
                chunks = _chunk_conflict_resolution(ctx, facts_per_chunk=5)
            elif comp == "Accurate_Retrieval":
                chunks = _chunk_ruler(ctx) if src.startswith("ruler_") else _chunk_narrative(ctx, target_chars=1400)
            elif comp == "Test_Time_Learning":
                chunks = _chunk_icl_examples(ctx)
            else:
                chunks = _chunk_narrative(ctx, target_chars=1500)

            raw_qs = list(row.get("questions") or [])
            raw_ans = list(row.get("answers") or [])
            limit_q = len(raw_qs)
            if comp == "Accurate_Retrieval" and src == "eventqa_65536":
                limit_q = min(limit_q, eventqa_per_doc)
            if qa_per_doc_cap is not None:
                limit_q = min(limit_q, qa_per_doc_cap)

            slug = re.sub(r"[^a-z0-9]+", "_", src.lower()).strip("_")
            doc_id = f"{COMPETENCY_SHORT[comp].lower()}_{slug}_{idx_in_src}"
            ns = f"mab_{doc_id}"

            qas: list[MABQuestion] = []
            for qi in range(limit_q):
                q_text = str(raw_qs[qi]).strip()
                ans_list = raw_ans[qi]
                if isinstance(ans_list, (list, tuple)):
                    gold = [str(a).strip() for a in ans_list if str(a).strip()]
                else:
                    gold = [str(ans_list).strip()] if str(ans_list).strip() else []
                qas.append(
                    MABQuestion(
                        qa_id=f"{doc_id}:q{qi:03d}",
                        competency=comp,
                        source=src,
                        namespace=ns,
                        question=q_text,
                        retrieval_query=_extract_retrieval_query(comp, src, q_text),
                        answers=gold,
                    )
                )

            docs.append(
                MABDocument(
                    doc_id=doc_id,
                    competency=comp,
                    source=src,
                    namespace=ns,
                    chunks=chunks,
                    questions=qas,
                )
            )
    return docs


# ---------------------------------------------------------------------------
# Suite Runner
# ---------------------------------------------------------------------------


def run_memoryagentbench_suite(
    system: Phase2MemorySystem,
    proxy: MeteredOpenRouterProxy,
    evaluator: Phase2Evaluator,
    docs: list[MABDocument],
    *,
    top_k: int = 15,
    max_chars: int = 14000,
    max_item_chars: int = 2200,
    write_workers: int = 4,
    read_workers: int = 14,
) -> dict[str, Any]:
    """Run MemoryAgentBench on one system, rotating cleanly per competency for lean RAM/FD footprint."""
    proxy.set_track("memoryagentbench")
    write_batch_latencies: list[float] = []
    recall_latencies: list[float] = []
    answer_latencies: list[float] = []
    records: list[dict[str, Any]] = []

    total_chunks = sum(len(d.chunks) for d in docs)
    total_qas = sum(len(d.questions) for d in docs)

    # Group docs by competency so backend rotates cleanly between competencies
    comp_groups: list[tuple[str, list[MABDocument]]] = []
    for comp in COMPETENCY_ORDER:
        grp = [d for d in docs if d.competency == comp]
        if grp:
            comp_groups.append((comp, grp))

    done_qas = 0
    for grp_idx, (comp, grp_docs) in enumerate(comp_groups, start=1):
        if grp_idx > 1:
            system.stop()
            system.start()

        grp_chunks = sum(len(d.chunks) for d in grp_docs)
        grp_qas = [q for d in grp_docs for q in d.questions]
        print(
            f"  [{system.name}] Competency {comp}: {len(grp_docs)} docs, {grp_chunks:,} chunks, {len(grp_qas)} QAs",
            flush=True,
        )

        # ---- Stage 1: Ingest all chunks in batch-128 commits (phase = "write") ----
        proxy.set_system_phase(system.name, "write")

        def _ingest_doc(doc: MABDocument) -> tuple[str, list[float]]:
            lats = system.add_chunks_batch(namespace=doc.namespace, chunks=doc.chunks)  # type: ignore[attr-defined]
            return doc.doc_id, lats

        eff_w = min(write_workers, max(1, len(grp_docs)))
        with ThreadPoolExecutor(max_workers=eff_w) as ex:
            futs = [ex.submit(_ingest_doc, d) for d in grp_docs]
            for fut in as_completed(futs):
                did, lats = fut.result()
                write_batch_latencies.extend(lats)
                print(f"    [{system.name}] ingested {did} ({len(lats)} batches)", flush=True)

        # ---- Stage 2: Catch up indexes + evaluate all QAs concurrently ----
        proxy.set_system_phase(system.name, "read")
        system.prepare_for_read([d.namespace for d in grp_docs])

        def _eval_qa(qa: MABQuestion) -> tuple[float, float, dict[str, Any]]:
            if system.name.startswith("machinedb"):
                pack = system.recall(
                    namespace=qa.namespace,
                    query=qa.retrieval_query,
                    top_k=top_k,
                    consistency="eventual",  # type: ignore[call-arg]
                )
            else:
                pack = system.recall(
                    namespace=qa.namespace,
                    query=qa.retrieval_query,
                    top_k=top_k,
                )
            ans, ans_ms = evaluator.answer_memoryagentbench(
                system_name=system.name,
                competency=qa.competency,
                source=qa.source,
                question=qa.question,
                recall_pack=pack,
                max_chars=max_chars,
                max_item_chars=max_item_chars,
            )
            correct = score_mab_answer(qa.competency, qa.source, ans, qa.answers)
            rec = {
                "qa_id": qa.qa_id,
                "competency": qa.competency,
                "source": qa.source,
                "question": qa.question[:200],
                "gold_answers": qa.answers,
                "model_answer": ans,
                "retrieved_count": len(pack.items),
                "correct": correct,
            }
            return pack.latency_ms, ans_ms, rec

        comp_records: list[dict[str, Any]] = []
        progress_step = max(25, len(grp_qas) // 8)
        with ThreadPoolExecutor(max_workers=max(1, read_workers)) as ex:
            futs = [ex.submit(_eval_qa, qa) for qa in grp_qas]
            for fut in as_completed(futs):
                r_ms, a_ms, rec = fut.result()
                recall_latencies.append(r_ms)
                answer_latencies.append(a_ms)
                comp_records.append(rec)
                records.append(rec)
                done_qas += 1
                if len(comp_records) % progress_step == 0 or len(comp_records) == len(grp_qas):
                    c_ok = sum(1 for r in comp_records if r["correct"])
                    print(
                        f"    [{system.name}] {COMPETENCY_SHORT[comp]} eval: "
                        f"{len(comp_records)}/{len(grp_qas)} (acc={100.0 * c_ok / len(comp_records):.1f}%)",
                        flush=True,
                    )

    records.sort(key=lambda r: r["qa_id"])

    by_competency: dict[str, dict[str, Any]] = {}
    by_source: dict[str, dict[str, Any]] = {}
    for comp in COMPETENCY_ORDER:
        rows = [r for r in records if r["competency"] == comp]
        if not rows:
            continue
        n = len(rows)
        ok = sum(1 for r in rows if r["correct"])
        by_competency[comp] = {
            "short": COMPETENCY_SHORT[comp],
            "total": n,
            "correct": ok,
            "accuracy_pct": round(100.0 * ok / n, 1),
        }
        for src in sorted({r["source"] for r in rows}):
            srows = [r for r in rows if r["source"] == src]
            sn = len(srows)
            sok = sum(1 for r in srows if r["correct"])
            by_source[src] = {
                "competency": comp,
                "total": sn,
                "correct": sok,
                "accuracy_pct": round(100.0 * sok / sn, 1),
            }

    # Macro average across the 4 competencies (standard MemoryAgentBench headline score)
    # plus micro average across all QAs
    comp_accs = [v["accuracy_pct"] for v in by_competency.values()]
    macro_acc = round(sum(comp_accs) / len(comp_accs), 1) if comp_accs else 0.0
    total_n = len(records)
    total_ok = sum(1 for r in records if r["correct"])
    micro_acc = round(100.0 * total_ok / total_n, 1) if total_n else 0.0

    return {
        "system": system.name,
        "label": system.label,
        "macro_accuracy_pct": macro_acc,
        "micro_accuracy_pct": micro_acc,
        "correct_count": total_ok,
        "total_questions": total_n,
        "total_docs": len(docs),
        "total_chunks_ingested": total_chunks,
        "by_competency": by_competency,
        "by_source": by_source,
        "write_batch_latency_ms": LatencyStats.from_samples(write_batch_latencies).to_dict(),
        "recall_latency_ms": LatencyStats.from_samples(recall_latencies).to_dict(),
        "answer_latency_ms": LatencyStats.from_samples(answer_latencies).to_dict(),
        "records": records,
    }


# ---------------------------------------------------------------------------
# Artifact Writer
# ---------------------------------------------------------------------------


def write_memoryagentbench_artifacts(results: dict[str, Any], out_dir: Path) -> tuple[Path, Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    json_path = out_dir / "memoryagentbench_results.json"
    md_path = out_dir / "memoryagentbench_report.md"

    json_path.write_text(json.dumps(results, indent=2), encoding="utf-8")

    meta = results["meta"]
    systems = results["system_order"]
    runs = results["systems"]
    metering = results["metering"]

    lines: list[str] = [
        "# MemoryAgentBench (ICLR 2026) Benchmark Report",
        "",
        f"- **Timestamp:** `{meta['timestamp']}`",
        f"- **Documents:** `{meta['total_docs']}` | **Ingested Episodes/Chunks:** `{meta['total_chunks']:,}` | **Total QAs:** `{meta['total_questions']:,}`",
        f"- **Models:** LLM=`{meta['llm_model']}`, Embeddings=`{meta['embed_model']}` | `top_k={meta['top_k']}`, `max_chars={meta['max_chars']}` | **Scoring:** 100% Deterministic Official Metrics (`$0.00` Judge)",
        "",
        "## Headline Summary (All 4 Official Competencies + Latency + Wire-Metered COGS)",
        "",
        "| System | Macro Avg (4 Comp) | Micro Avg | Conflict Res (CR) | Accurate Retr (AR) | Test-Time Learn (TTL) | Long-Range (LRU) | Write Batch P50 | Recall P50 | Embed Cost | Op COGS ($) |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]

    for s in systems:
        if s not in runs:
            continue
        r = runs[s]
        m = metering.get(s, {})
        bc = r["by_competency"]
        cr = bc.get("Conflict_Resolution", {}).get("accuracy_pct", 0.0)
        ar = bc.get("Accurate_Retrieval", {}).get("accuracy_pct", 0.0)
        ttl = bc.get("Test_Time_Learning", {}).get("accuracy_pct", 0.0)
        lru = bc.get("Long_Range_Understanding", {}).get("accuracy_pct", 0.0)
        w_p50 = r["write_batch_latency_ms"]["p50_ms"]
        rec_p50 = r["recall_latency_ms"]["p50_ms"]
        emb_cost = m.get("write_embed", {}).get("cost_usd", 0.0) + m.get("read_embed", {}).get("cost_usd", 0.0)
        op_cost = m.get("operational_total", {}).get("cost_usd", 0.0)
        lines.append(
            f"| {r['label']} | **{r['macro_accuracy_pct']:.1f}%** | {r['micro_accuracy_pct']:.1f}% ({r['correct_count']}/{r['total_questions']}) | "
            f"{cr:.1f}% | {ar:.1f}% | {ttl:.1f}% | {lru:.1f}% | "
            f"{w_p50:.1f} ms | {rec_p50:.1f} ms | ${emb_cost:.4f} | ${op_cost:.4f} |"
        )

    lines.extend(["", "## Per-Source Breakdown", ""])
    all_sources: list[str] = []
    for s in systems:
        if s in runs:
            for src in runs[s]["by_source"]:
                if src not in all_sources:
                    all_sources.append(src)

    header = "| Source | Competency | QAs | " + " | ".join(runs[s]["label"] for s in systems if s in runs) + " |"
    sep = "| --- | --- | ---: | " + " | ".join("---:" for s in systems if s in runs) + " |"
    lines.extend([header, sep])
    for src in all_sources:
        first_run = next(runs[s]["by_source"][src] for s in systems if s in runs and src in runs[s]["by_source"])
        row = [f"`{src}`", COMPETENCY_SHORT[first_run["competency"]], str(first_run["total"])]
        for s in systems:
            if s not in runs:
                continue
            v = runs[s]["by_source"].get(src)
            row.append(f"{v['accuracy_pct']:.1f}%" if v else "—")
        lines.append("| " + " | ".join(row) + " |")

    md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return json_path, md_path
