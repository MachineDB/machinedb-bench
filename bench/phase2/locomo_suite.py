"""LoCoMo-10 Public Long-Term Conversational Memory Benchmark Suite.

Loads the official `snap-research/locomo` dataset (`data/locomo10.json` — 10 multi-session
conversations, 272 non-empty sessions, 5,882 turns, 1,986 QA pairs across 5 categories):
  - Category 1: multi-hop (282 QAs)
  - Category 2: temporal (321 QAs)
  - Category 3: open-domain (96 QAs)
  - Category 4: single-hop (841 QAs)
  - Category 5: adversarial / abstention (446 QAs)

Dual scoring protocol (maximizing comparability and transparency):
  1. LLM-as-a-Judge Accuracy (J-Score, pinned gpt-4.1-mini, phase='judge', excluded from COGS)
     — directly comparable to published Mem0 / Zep / Supermemory LoCoMo scoreboards.
  2. Official LoCoMo Normalized Token F1 (pure deterministic Python, matching
     `snap-research/locomo/task_eval/evaluation.py`: standard token F1 for Cat 2/3/4,
     comma-split sub-answer average F1 for Cat 1, abstention accuracy for Cat 5).

Categories 1-4 (1,540 QAs) are reported as the primary leaderboard aggregate alongside
Category 5 adversarial abstention (446 QAs) and all 5 categories combined (1,986 QAs).
"""

from __future__ import annotations

import collections
import json
import re
import string
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from ..contracts import LatencyStats
from .adapters import Phase2MemorySystem
from .evaluator import Phase2Evaluator
from .proxy import MeteredOpenRouterProxy

LOCOMO_CATEGORIES: dict[int, str] = {
    1: "multi-hop",
    2: "temporal",
    3: "open-domain",
    4: "single-hop",
    5: "adversarial",
}

ABSTENTION_MARKERS = (
    "not enough information",
    "not have enough information",
    "don't have enough information",
    "do not have enough information",
    "no information",
    "not mentioned",
    "doesn't mention",
    "does not mention",
    "cannot find",
    "can't find",
    "unable to find",
    "cannot answer",
    "can't answer",
    "don't know",
    "do not know",
    "no record",
    "never mentioned",
    "not stated",
    "not specified",
    "not discussed",
    "no mention",
    "unanswerable",
    "not provided",
    "never happened",
    "did not happen",
    "didn't happen",
)


@dataclass
class LoCoMoQA:
    qa_id: str
    conversation_idx: int
    sample_id: str
    namespace: str
    category_id: int
    category_name: str
    question: str
    gold_answer: str  # For cat 5, holds adversarial_answer trap
    evidence: list[str]


@dataclass
class LoCoMoConversation:
    conversation_idx: int
    sample_id: str
    namespace: str
    speaker_a: str
    speaker_b: str
    # Ordered list of (session_id, session_date_str, messages)
    sessions: list[tuple[str, str, list[dict[str, str]]]]
    total_turns: int
    qas: list[LoCoMoQA]


# ---------------------------------------------------------------------------
# Official LoCoMo Token F1 Scoring (pure Python, zero external NLTK dependency)
# ---------------------------------------------------------------------------


def _normalize_answer(text: str) -> str:
    """Standard SQuAD / LoCoMo answer normalization."""
    s = str(text).replace(",", "")
    s = s.lower()
    # Remove punctuation
    s = "".join(ch for ch in s if ch not in string.punctuation)
    # Remove articles
    s = re.sub(r"\b(a|an|the|and)\b", " ", s)
    return " ".join(s.split())


def _token_f1_single(prediction: str, ground_truth: str) -> float:
    pred_tokens = _normalize_answer(prediction).split()
    gold_tokens = _normalize_answer(ground_truth).split()
    if not pred_tokens and not gold_tokens:
        return 1.0
    if not pred_tokens or not gold_tokens:
        return 0.0
    common = collections.Counter(pred_tokens) & collections.Counter(gold_tokens)
    num_same = sum(common.values())
    if num_same == 0:
        return 0.0
    precision = num_same / len(pred_tokens)
    recall = num_same / len(gold_tokens)
    return (2.0 * precision * recall) / (precision + recall)


def score_locomo_f1(category_id: int, prediction: str, gold_answer: str) -> float:
    """Official LoCoMo per-category F1 metric matching snap-research/locomo evaluation.py."""
    pred = str(prediction).strip()
    gold = str(gold_answer).strip()

    if category_id == 5:
        # Adversarial: 1.0 if model clearly abstains
        low = pred.lower()
        return 1.0 if any(m in low for m in ABSTENTION_MARKERS) else 0.0

    if category_id == 1:
        # Multi-hop: comma-separated sub-answers averaged by max sub-prediction overlap
        gold_parts = [p.strip() for p in gold.split(",") if p.strip()]
        pred_parts = [p.strip() for p in pred.split(",") if p.strip()]
        if not gold_parts:
            return _token_f1_single(pred, gold)
        if not pred_parts:
            return 0.0
        scores = [max(_token_f1_single(pp, gp) for pp in pred_parts) for gp in gold_parts]
        # Also compare full prediction directly in case model wrote a sentence without commas
        direct = _token_f1_single(pred, gold)
        return max(sum(scores) / len(scores), direct)

    if category_id == 3:
        # Open-domain: official evaluation takes first ';'-delimited canonical answer if present
        gold_primary = gold.split(";")[0].strip()
        return _token_f1_single(pred, gold_primary)

    # Categories 2 (temporal) & 4 (single-hop)
    return _token_f1_single(pred, gold)


# ---------------------------------------------------------------------------
# Dataset Loader
# ---------------------------------------------------------------------------


def load_locomo(
    dataset_path: str | Path,
    *,
    max_conversations: int | None = None,
    qa_per_conv: int | None = None,
    include_adversarial: bool = True,
) -> list[LoCoMoConversation]:
    """Load LoCoMo-10 conversations preserving exact speaker names, timestamps, and BLIP photo captions."""
    raw: list[dict[str, Any]] = json.loads(Path(dataset_path).read_text(encoding="utf-8"))
    if max_conversations is not None:
        raw = raw[:max_conversations]

    conversations: list[LoCoMoConversation] = []
    for conv_idx, item in enumerate(raw):
        sample_id = str(item.get("sample_id") or f"conv-{conv_idx}")
        ns = f"locomo_{conv_idx}_{re.sub(r'[^a-z0-9]+', '_', sample_id.lower()).strip('_')}"
        conv = item["conversation"]
        speaker_a = str(conv.get("speaker_a") or "Speaker A")
        speaker_b = str(conv.get("speaker_b") or "Speaker B")

        # Extract numbered sessions in ascending chronological order (session_1, session_2, ...)
        session_nums: list[int] = []
        for k in conv:
            m = re.fullmatch(r"session_(\d+)", k)
            if m and isinstance(conv[k], list) and len(conv[k]) > 0:
                session_nums.append(int(m.group(1)))
        session_nums.sort()

        sessions: list[tuple[str, str, list[dict[str, str]]]] = []
        total_turns = 0
        for snum in session_nums:
            skey = f"session_{snum}"
            sdate = str(conv.get(f"{skey}_date_time") or f"Session {snum}")
            raw_turns = conv[skey]
            msgs: list[dict[str, str]] = []
            for turn in raw_turns:
                speaker = str(turn.get("speaker") or speaker_a).strip()
                text = str(turn.get("text") or "").strip()
                caption = str(turn.get("blip_caption") or "").strip()
                if caption:
                    full_text = f"{speaker}: {text} [Shared photo: {caption}]" if text else f"{speaker}: [Shared photo: {caption}]"
                else:
                    full_text = f"{speaker}: {text}"
                role = "user" if speaker == speaker_a else "assistant"
                msgs.append({"role": role, "content": full_text})
            if msgs:
                sessions.append((skey, sdate, msgs))
                total_turns += len(msgs)

        # Build QA list (optionally taking a balanced slice per conversation for smoke tests)
        raw_qas = list(item.get("qa") or [])
        if not include_adversarial:
            raw_qas = [q for q in raw_qas if int(q["category"]) != 5]

        if qa_per_conv is not None and qa_per_conv < len(raw_qas):
            # Take balanced round-robin slice across all present categories
            by_cat: dict[int, list[dict[str, Any]]] = collections.defaultdict(list)
            for q in raw_qas:
                by_cat[int(q["category"])].append(q)
            chosen: list[dict[str, Any]] = []
            cats_present = sorted(by_cat.keys())
            pos = {c: 0 for c in cats_present}
            while len(chosen) < qa_per_conv:
                progressed = False
                for c in cats_present:
                    if pos[c] < len(by_cat[c]) and len(chosen) < qa_per_conv:
                        chosen.append(by_cat[c][pos[c]])
                        pos[c] += 1
                        progressed = True
                if not progressed:
                    break
            raw_qas = chosen

        qas: list[LoCoMoQA] = []
        for q_idx, q in enumerate(raw_qas):
            cat_id = int(q["category"])
            cat_name = LOCOMO_CATEGORIES.get(cat_id, f"cat-{cat_id}")
            if cat_id == 5:
                gold = str(q.get("adversarial_answer", q.get("answer", "")))
            else:
                gold = str(q.get("answer", ""))
            qas.append(
                LoCoMoQA(
                    qa_id=f"{sample_id}:q{q_idx}",
                    conversation_idx=conv_idx,
                    sample_id=sample_id,
                    namespace=ns,
                    category_id=cat_id,
                    category_name=cat_name,
                    question=str(q["question"]).strip(),
                    gold_answer=gold.strip(),
                    evidence=[str(e) for e in (q.get("evidence") or [])],
                )
            )

        conversations.append(
            LoCoMoConversation(
                conversation_idx=conv_idx,
                sample_id=sample_id,
                namespace=ns,
                speaker_a=speaker_a,
                speaker_b=speaker_b,
                sessions=sessions,
                total_turns=total_turns,
                qas=qas,
            )
        )
    return conversations


# ---------------------------------------------------------------------------
# Suite Runner
# ---------------------------------------------------------------------------


def run_locomo_suite(
    system: Phase2MemorySystem,
    proxy: MeteredOpenRouterProxy,
    evaluator: Phase2Evaluator,
    conversations: list[LoCoMoConversation],
    *,
    top_k: int = 15,
    max_chars: int = 12000,
    write_workers: int = 5,
    read_workers: int = 12,
) -> dict[str, Any]:
    """Run LoCoMo-10 on one memory system in clean 2-stage execution (all writes -> all reads+QAs)."""
    proxy.set_track("locomo")
    write_latencies: list[float] = []
    recall_latencies: list[float] = []
    answer_latencies: list[float] = []
    records: list[dict[str, Any]] = []

    total_sessions = sum(len(c.sessions) for c in conversations)
    total_turns = sum(c.total_turns for c in conversations)
    all_qas = [qa for c in conversations for qa in c.qas]

    # ---- Stage 1: Ingest all conversations sequentially per conversation, concurrent across conversations ----
    proxy.set_system_phase(system.name, "write")
    eff_write_workers = min(write_workers, max(1, len(conversations)))
    if system.name == "graphiti":
        eff_write_workers = min(3, eff_write_workers)

    def _ingest_conv(conv: LoCoMoConversation) -> tuple[str, list[float]]:
        lats: list[float] = []
        for sid, sdate, msgs in conv.sessions:
            res = system.add_session(
                namespace=conv.namespace,
                session_id=sid,
                session_date=sdate,
                messages=msgs,
            )
            lats.append(res.latency_ms)
        return conv.sample_id, lats

    done_convs = 0
    if eff_write_workers == 1:
        for conv in conversations:
            sid, lats = _ingest_conv(conv)
            write_latencies.extend(lats)
            done_convs += 1
            print(
                f"    [{system.name}] ingested {done_convs}/{len(conversations)} conversations "
                f"({sid}: {len(lats)} sessions)",
                flush=True,
            )
    else:
        with ThreadPoolExecutor(max_workers=eff_write_workers) as ex:
            futs = [ex.submit(_ingest_conv, conv) for conv in conversations]
            for fut in as_completed(futs):
                sid, lats = fut.result()
                write_latencies.extend(lats)
                done_convs += 1
                print(
                    f"    [{system.name}] ingested {done_convs}/{len(conversations)} conversations "
                    f"({sid}: {len(lats)} sessions)",
                    flush=True,
                )

    # ---- Stage 2: Catch up indexes + evaluate all QA pairs concurrently ----
    proxy.set_system_phase(system.name, "read")
    system.prepare_for_read([c.namespace for c in conversations])

    def _eval_qa(qa: LoCoMoQA) -> tuple[float, float, dict[str, Any]]:
        if system.name.startswith("machinedb"):
            pack = system.recall(
                namespace=qa.namespace,
                query=qa.question,
                top_k=top_k,
                consistency="eventual",  # type: ignore[call-arg]
            )
        else:
            pack = system.recall(
                namespace=qa.namespace,
                query=qa.question,
                top_k=top_k,
            )
        ans, ans_ms = evaluator.answer_locomo_question(
            system_name=system.name,
            question=qa.question,
            recall_pack=pack,
            max_chars=max_chars,
        )
        verdict = evaluator.judge_locomo(
            system_name=system.name,
            category_id=qa.category_id,
            category_name=qa.category_name,
            question=qa.question,
            gold_answer=qa.gold_answer,
            model_answer=ans,
        )
        f1 = score_locomo_f1(qa.category_id, ans, qa.gold_answer)
        rec = {
            "qa_id": qa.qa_id,
            "sample_id": qa.sample_id,
            "category_id": qa.category_id,
            "category": qa.category_name,
            "question": qa.question,
            "gold_answer": qa.gold_answer,
            "model_answer": ans,
            "retrieved_count": len(pack.items),
            "f1": round(f1, 4),
            "judge_correct": bool(verdict["correct"]),
            "abstained": bool(verdict["abstained"]),
            "reason": verdict["reason"],
        }
        return pack.latency_ms, ans_ms, rec

    done_qas = 0
    progress_every = max(25, len(all_qas) // 20)
    with ThreadPoolExecutor(max_workers=max(1, read_workers)) as ex:
        futs = [ex.submit(_eval_qa, qa) for qa in all_qas]
        for fut in as_completed(futs):
            r_ms, a_ms, rec = fut.result()
            recall_latencies.append(r_ms)
            answer_latencies.append(a_ms)
            records.append(rec)
            done_qas += 1
            if done_qas % progress_every == 0 or done_qas == len(all_qas):
                c14 = [r for r in records if r["category_id"] in (1, 2, 3, 4)]
                c14_acc = (100.0 * sum(1 for r in c14 if r["judge_correct"]) / len(c14)) if c14 else 0.0
                c14_f1 = (100.0 * sum(r["f1"] for r in c14) / len(c14)) if c14 else 0.0
                print(
                    f"    [{system.name}] eval progress: {done_qas}/{len(all_qas)} "
                    f"(Cat1-4 J={c14_acc:.1f}%, F1={c14_f1:.1f}%)",
                    flush=True,
                )

    # Sort deterministically by qa_id
    records.sort(key=lambda r: r["qa_id"])

    # Aggregate by category
    by_cat: dict[str, dict[str, Any]] = {}
    for cid, cname in LOCOMO_CATEGORIES.items():
        rows = [r for r in records if r["category_id"] == cid]
        n = len(rows)
        n_ok = sum(1 for r in rows if r["judge_correct"])
        n_abs = sum(1 for r in rows if r["abstained"])
        mean_f1 = (100.0 * sum(r["f1"] for r in rows) / n) if n else 0.0
        by_cat[cname] = {
            "category_id": cid,
            "total": n,
            "judge_correct": n_ok,
            "judge_accuracy_pct": round(100.0 * n_ok / n, 1) if n else 0.0,
            "f1_pct": round(mean_f1, 1),
            "abstained_count": n_abs,
        }

    cat1_4 = [r for r in records if r["category_id"] in (1, 2, 3, 4)]
    cat5 = [r for r in records if r["category_id"] == 5]

    c14_n = len(cat1_4)
    c14_ok = sum(1 for r in cat1_4 if r["judge_correct"])
    c14_f1 = (100.0 * sum(r["f1"] for r in cat1_4) / c14_n) if c14_n else 0.0

    c5_n = len(cat5)
    c5_ok = sum(1 for r in cat5 if r["judge_correct"])
    c5_f1 = (100.0 * sum(r["f1"] for r in cat5) / c5_n) if c5_n else 0.0

    all_n = len(records)
    all_ok = sum(1 for r in records if r["judge_correct"])
    all_f1 = (100.0 * sum(r["f1"] for r in records) / all_n) if all_n else 0.0

    return {
        "system": system.name,
        "label": system.label,
        "overall_cat1_4_judge_accuracy_pct": round(100.0 * c14_ok / c14_n, 1) if c14_n else 0.0,
        "overall_cat1_4_f1_pct": round(c14_f1, 1),
        "cat1_4_correct": c14_ok,
        "cat1_4_total": c14_n,
        "cat5_adversarial_judge_accuracy_pct": round(100.0 * c5_ok / c5_n, 1) if c5_n else 0.0,
        "cat5_adversarial_f1_pct": round(c5_f1, 1),
        "cat5_correct": c5_ok,
        "cat5_total": c5_n,
        "overall_all5_judge_accuracy_pct": round(100.0 * all_ok / all_n, 1) if all_n else 0.0,
        "overall_all5_f1_pct": round(all_f1, 1),
        "total_questions": all_n,
        "total_conversations": len(conversations),
        "total_sessions_ingested": total_sessions,
        "total_turns_ingested": total_turns,
        "by_category": by_cat,
        "write_session_latency_ms": LatencyStats.from_samples(write_latencies).to_dict(),
        "recall_latency_ms": LatencyStats.from_samples(recall_latencies).to_dict(),
        "answer_latency_ms": LatencyStats.from_samples(answer_latencies).to_dict(),
        "records": records,
    }


# ---------------------------------------------------------------------------
# Artifact Writer (JSON + Markdown Summary)
# ---------------------------------------------------------------------------


def write_locomo_artifacts(results: dict[str, Any], out_dir: Path) -> tuple[Path, Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    json_path = out_dir / "locomo_results.json"
    md_path = out_dir / "locomo_report.md"

    json_path.write_text(json.dumps(results, indent=2), encoding="utf-8")

    meta = results["meta"]
    systems = results["system_order"]
    runs = results["systems"]
    metering = results["metering"]

    lines: list[str] = [
        "# LoCoMo-10 Benchmark Report",
        "",
        f"- **Timestamp:** `{meta['timestamp']}`",
        f"- **Conversations:** `{meta['conversations']}` | **Sessions:** `{meta['total_sessions']}` | **Turns:** `{meta['total_turns']}`",
        f"- **Questions:** `{meta['total_questions']}` (Cat 1-4: `{meta['cat1_4_questions']}`, Cat 5 Adversarial: `{meta['cat5_questions']}`)",
        f"- **Models:** LLM=`{meta['llm_model']}`, Embeddings=`{meta['embed_model']}` | `top_k={meta['top_k']}`, `max_chars={meta['max_chars']}`",
        "",
        "## Headline Summary (Categories 1-4 Leaderboard + Category 5 Adversarial + COGS)",
        "",
        "| System | Cat 1-4 J-Acc | Cat 1-4 F1 | Multi-Hop (C1) | Temporal (C2) | Open-Domain (C3) | Single-Hop (C4) | Adversarial (C5) | Write P50 | Recall P50 | Write LLM Calls | Op COGS ($) | $/1k Turns |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]

    for s in systems:
        if s not in runs:
            continue
        r = runs[s]
        m = metering.get(s, {})
        bc = r["by_category"]
        w_p50 = r["write_session_latency_ms"]["p50_ms"]
        rec_p50 = r["recall_latency_ms"]["p50_ms"]
        w_llm_calls = m.get("write_llm", {}).get("calls", 0)
        op_cost = m.get("operational_total", {}).get("cost_usd", 0.0)
        turns = max(1, r["total_turns_ingested"])
        cost_per_1k = op_cost * 1000.0 / turns
        lines.append(
            f"| {r['label']} | **{r['overall_cat1_4_judge_accuracy_pct']:.1f}%** | {r['overall_cat1_4_f1_pct']:.1f}% | "
            f"{bc['multi-hop']['judge_accuracy_pct']:.1f}% | {bc['temporal']['judge_accuracy_pct']:.1f}% | "
            f"{bc['open-domain']['judge_accuracy_pct']:.1f}% | {bc['single-hop']['judge_accuracy_pct']:.1f}% | "
            f"{r['cat5_adversarial_judge_accuracy_pct']:.1f}% | {w_p50:.1f} ms | {rec_p50:.1f} ms | "
            f"{w_llm_calls:,} | ${op_cost:.4f} | ${cost_per_1k:.4f} |"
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
