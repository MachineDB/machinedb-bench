"""Phase 2 conversational memory adapters for MachineDB, Mem0, Graphiti, and pgvector RAG.

Every system exposes the exact same high-level agent memory operations so Track 2A
(Enterprise Governance) and Track 2B (LongMemEval) can run identically and fairly
across all six configurations while metering all hidden write-path LLM/embedding calls.
"""

from __future__ import annotations

import asyncio
import json
import os
import re
import shutil
import tempfile
import threading
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Protocol

import httpx
import psycopg

from ..adapters.machinedb_http import MachineDbHttpAdapter
from ..adapters.postgres_common import EphemeralPostgres
from ..contracts import EpisodeInput
from .proxy import MeteredOpenRouterProxy

# Silence vendor telemetry so benchmarks have zero background telemetry noise
os.environ.setdefault("MEM0_TELEMETRY", "false")
os.environ.setdefault("GRAPHITI_TELEMETRY_ENABLED", "false")
os.environ.setdefault("POSTHOG_DISABLED", "true")

LLM_MODEL = "gpt-4.1-mini"
EMBED_MODEL = "text-embedding-3-small"
EMBED_DIMS = 1536


@dataclass
class RetrievedItem:
    text: str
    boundary: str = "unclassified"  # "verified_claim" | "untrusted_data" | "unclassified"
    instruction_eligible: bool = False
    timestamp: str | None = None
    source_ref: str | None = None
    score: float | None = None


@dataclass
class OpTiming:
    latency_ms: float
    ref_id: str | None = None
    meta: dict[str, Any] = field(default_factory=dict)


@dataclass
class RecallPack:
    items: list[RetrievedItem]
    latency_ms: float


class Phase2MemorySystem(Protocol):
    name: str
    label: str
    uses_write_llm: bool
    supports_native_governance: bool

    def start(self) -> None: ...
    def stop(self) -> None: ...
    def prepare_for_read(self, namespaces: list[str]) -> None: ...

    def add_session(
        self,
        *,
        namespace: str,
        session_id: str,
        session_date: str,
        messages: list[dict[str, str]],
        untrusted: bool = False,
        branch_id: str | None = None,
    ) -> OpTiming: ...

    def assert_or_supersede_fact(
        self,
        *,
        namespace: str,
        claim_key: str,
        fact_text: str,
        event_time: str,
        supersedes: bool = False,
        branch_id: str | None = None,
        evidence_ref: str | None = None,
    ) -> OpTiming: ...

    def purge_record(
        self,
        *,
        namespace: str,
        ref_id: str | None,
        query_hint: str,
        reason: str = "gdpr_erasure",
    ) -> OpTiming: ...

    def fork_speculative_branch(self, *, namespace: str, branch_name: str) -> str | None: ...
    def drop_speculative_branch(self, *, namespace: str, branch_id: str | None) -> OpTiming: ...

    def recall(
        self,
        *,
        namespace: str,
        query: str,
        top_k: int = 8,
        branch_id: str | None = None,
    ) -> RecallPack: ...


def _parse_iso_dt(date_str: str) -> datetime:
    """Parse ISO-8601, LongMemEval ('YYYY/MM/DD (Day) HH:MM'), or LoCoMo ('1:56 pm on 8 May, 2023') timestamps to UTC."""
    s = date_str.strip()
    m = re.match(r"(\d{4})/(\d{2})/(\d{2})\s*(?:\([^)]*\))?\s*(\d{2}):(\d{2})", s)
    if m:
        y, mo, d, hh, mm = map(int, m.groups())
        return datetime(y, mo, d, hh, mm, tzinfo=timezone.utc)
    # LoCoMo format: "1:56 pm on 8 May, 2023"
    m_locomo = re.match(
        r"(\d{1,2}):(\d{2})\s*([ap]m)\s+on\s+(\d{1,2})\s+([A-Za-z]+),?\s+(\d{4})",
        s,
        re.IGNORECASE,
    )
    if m_locomo:
        hh_s, mm_s, ampm, day_s, mon_s, yr_s = m_locomo.groups()
        for fmt in ("%I:%M %p %d %B %Y", "%I:%M %p %d %b %Y"):
            try:
                dt = datetime.strptime(f"{hh_s}:{mm_s} {ampm.upper()} {day_s} {mon_s} {yr_s}", fmt)
                return dt.replace(tzinfo=timezone.utc)
            except ValueError:
                continue
    try:
        dt = datetime.fromisoformat(s.replace("Z", "+00:00"))
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return dt.astimezone(timezone.utc)
    except ValueError:
        return datetime(2026, 1, 1, 0, 0, tzinfo=timezone.utc)


def _iso_z(date_str: str) -> str:
    return _parse_iso_dt(date_str).strftime("%Y-%m-%dT%H:%M:%SZ")


def _clean_bm25_query(query: str) -> str:
    """Turn natural-language questions into clean Tantivy BM25 keyword queries."""
    stop = {
        "what", "where", "when", "who", "which", "how", "did", "do", "does",
        "is", "are", "was", "were", "the", "a", "an", "of", "to", "in", "on",
        "for", "with", "at", "by", "from", "about", "my", "our", "your", "i",
        "me", "we", "you", "it", "this", "that", "these", "those", "have",
        "has", "had", "be", "been", "being", "can", "could", "would", "should",
        "will", "currently", "currently?", "please", "tell", "give", "find",
        "and", "or", "but", "not", "if", "so", "than", "then", "now", "today",
    }
    tokens = re.findall(r"[A-Za-z0-9][A-Za-z0-9_\-\.]*", query)
    kept = [t for t in tokens if t.lower() not in stop and len(t) > 1]
    if not kept:
        kept = tokens
    return " ".join(kept[:16]) if kept else query


# ---------------------------------------------------------------------------
# 1 & 2. MachineDB (Direct Governed API + Optional App-Layer Structured Extractor)
# ---------------------------------------------------------------------------


class _MachineDbBase:
    """Shared MachineDB Phase 2 base backed by a SINGLE compiled `machinedb-agent` release binary
    using dynamic wildcard scopes (`MACHINEDB_AGENT_SCOPE_KEYS="*"`), optional encrypted HNSW
    vector embeddings, and DB-layer `X-MachineDB-Exclude-Untrusted` enforcement.
    """

    supports_native_governance = True

    def __init__(
        self,
        proxy: MeteredOpenRouterProxy,
        *,
        scopes: list[str],
        use_embeddings: bool,
        use_extractor: bool,
        multi_hop: bool = False,
    ) -> None:
        self._proxy = proxy
        self._use_embeddings = use_embeddings
        self._use_extractor = use_extractor
        self._multi_hop = multi_hop
        # Single `machinedb-agent` process dynamically serving unlimited isolated scopes via "*"!
        self._adapter = MachineDbHttpAdapter(scopes=["*"])
        self._lock = threading.Lock()
        # Track active canonical version_ref & exact text per version_ref
        self._claim_refs: dict[tuple[str, str | None, str], str] = {}
        self._claim_texts_by_vref: dict[str, str] = {}
        self._last_evidence_ref: dict[str, str] = {}
        self._seq = 0
        self._llm_http = httpx.Client(timeout=150.0)

    def _adapter_for(self, _namespace: str) -> MachineDbHttpAdapter:
        return self._adapter

    def _next_id(self, prefix: str) -> str:
        with self._lock:
            self._seq += 1
            return f"{prefix}-{self._seq}"

    def _embed(self, texts: list[str], *, phase: str) -> list[list[float]]:
        url = self._proxy.base_url_for_tag(self.name, phase) + "/embeddings"
        # Cap individual inputs below text-embedding-3-small's 8,191-token limit and keep each
        # HTTP batch comfortably under the 300K-token per-request ceiling.
        safe_texts = [t[:20000] if len(t) > 20000 else t for t in texts]

        def _post_batch(items: list[str]) -> list[list[float]]:
            last_err: Exception | None = None
            for attempt in range(4):
                try:
                    resp = self._llm_http.post(
                        url,
                        headers={"Authorization": "Bearer local-proxy"},
                        json={"model": EMBED_MODEL, "input": items},
                    )
                    resp.raise_for_status()
                    data = resp.json()["data"]
                    data.sort(key=lambda d: d["index"])
                    return [d["embedding"] for d in data]
                except (httpx.TransportError, httpx.HTTPStatusError) as exc:
                    last_err = exc
                    if attempt < 3:
                        time.sleep(0.4 * (2**attempt))
                        continue
                    raise
            assert last_err is not None
            raise last_err

        out: list[list[float]] = []
        batch: list[str] = []
        batch_chars = 0
        for txt in safe_texts:
            if batch and (batch_chars + len(txt) > 120000 or len(batch) >= 64):
                out.extend(_post_batch(batch))
                batch = []
                batch_chars = 0
            batch.append(txt)
            batch_chars += len(txt)
        if batch:
            out.extend(_post_batch(batch))
        return out

    def start(self) -> None:
        if self._llm_http.is_closed:
            self._llm_http = httpx.Client(timeout=150.0)
        self._adapter = MachineDbHttpAdapter(scopes=["*"])
        self._adapter.start()

    def stop(self) -> None:
        self._llm_http.close()
        self._adapter.stop()

    def prepare_for_read(self, namespaces: list[str]) -> None:
        """Catch up each scope's Tantivy index once after bulk ingestion for steady-state reads."""
        for ns in namespaces:
            self._adapter.recall(
                "warmup",
                scope_keys=[ns],
                max_segments=1,
                max_context_tokens=65536,
                consistency="current",
            )

    def _extract_session_claims(
        self,
        *,
        namespace: str,
        session_date: str,
        messages: list[dict[str, str]],
    ) -> list[dict[str, str]]:
        """Single metered LLM call per session implementing 'Models Propose; MachineDB Commits'."""
        transcript = "\n".join(f"{m['role'].upper()}: {m['content']}" for m in messages)
        existing_keys = sorted(
            {
                ck
                for (ns, br, ck) in self._claim_refs
                if ns == namespace and br is None
            }
        )
        prompt = (
            "Extract concise, dated factual claims stated by the user or confirmed in this conversation. "
            "Focus on personal facts, preferences, events with dates, quantities, and updates/changes.\n"
            "Return strict JSON: {\"claims\": [{\"claim_key\": \"snake_case_topic_key\", "
            "\"fact\": \"dated concise factual statement\", \"updates_existing\": true/false}]}.\n"
            "If a fact updates or replaces an earlier fact on one of the existing claim_keys below, "
            "reuse that EXACT claim_key and set updates_existing=true.\n"
            f"Session date: {session_date}\n"
            f"Existing claim_keys: {json.dumps(existing_keys[:40])}\n"
            "Keep at most 8 atomic claims. Return {\"claims\": []} if there are no durable user facts."
        )
        url = self._proxy.base_url_for_tag(self.name, "write") + "/chat/completions"
        resp = self._llm_http.post(
            url,
            headers={"Authorization": "Bearer local-proxy"},
            json={
                "model": LLM_MODEL,
                "temperature": 0.0,
                "response_format": {"type": "json_object"},
                "messages": [
                    {"role": "system", "content": prompt},
                    {"role": "user", "content": transcript[:14000]},
                ],
                "max_tokens": 700,
            },
        )
        if resp.status_code >= 400:
            return []
        try:
            content = resp.json()["choices"][0]["message"]["content"]
            parsed = json.loads(content)
            claims = parsed.get("claims", [])
            return [c for c in claims if isinstance(c, dict) and c.get("fact") and c.get("claim_key")]
        except Exception:
            return []

    def add_session(
        self,
        *,
        namespace: str,
        session_id: str,
        session_date: str,
        messages: list[dict[str, str]],
        untrusted: bool = False,
        branch_id: str | None = None,
    ) -> OpTiming:
        t0 = time.perf_counter()
        iso_ts = _iso_z(session_date)
        episode_ids: list[str] = []

        # Group into crisp 1-exchange (user + assistant pair) chunks matching PgVectorRagSystem's
        # granularity; POST /v1/episodes/batch shares one F_FULLFSYNC barrier across the whole session.
        chunks: list[str] = []
        buf: list[str] = []
        for m in messages:
            buf.append(f"[{session_date}] {m['role'].upper()}: {m['content']}")
            if m["role"] == "assistant" or len(buf) >= 2:
                chunks.append("\n".join(buf))
                buf = []
        if buf:
            chunks.append("\n".join(buf))

        # If writing inside a speculative branch, isolate as branch-scoped M3 claim rather than
        # mutating main's episode index (matching MachineDB's M3 branch isolation model).
        if branch_id is not None:
            for idx, chunk in enumerate(chunks):
                ck = f"branch_note:{session_id}:{idx}"
                res = self.assert_or_supersede_fact(
                    namespace=namespace,
                    claim_key=ck,
                    fact_text=chunk,
                    event_time=session_date,
                    supersedes=False,
                    branch_id=branch_id,
                )
                if res.ref_id:
                    episode_ids.append(res.ref_id)
            return OpTiming(
                latency_ms=(time.perf_counter() - t0) * 1000.0,
                ref_id=episode_ids[0] if episode_ids else None,
                meta={"episode_ids": episode_ids},
            )

        chunk_vecs: list[list[float]] | None = None
        if self._use_embeddings and chunks:
            chunk_vecs = self._embed(chunks, phase="write")

        batch_items: list[tuple[EpisodeInput, str]] = []
        for idx, chunk in enumerate(chunks):
            ep_key = f"{namespace}-{session_id}-{idx}"
            batch_items.append(
                (
                    EpisodeInput(
                        key=ep_key,
                        scope_key=namespace,
                        content=chunk,
                        content_type="text",
                        actor="tool" if untrusted else "user",
                        event_time=iso_ts,
                        source_kind="email" if untrusted else "chat",
                        source_reference=f"{session_id}#{idx}",
                        metadata={
                            "session_id": session_id,
                            "session_date": session_date,
                            "untrusted": untrusted,
                        },
                        embedding=chunk_vecs[idx] if chunk_vecs is not None else None,
                    ),
                    self._next_id(f"ep-{ep_key}"),
                )
            )
        # Send in bounded batches (<= 128) sharing one F_FULLFSYNC durability barrier per session
        for start in range(0, len(batch_items), 128):
            receipts = self._adapter_for(namespace).ingest_episodes_batch(
                batch_items[start : start + 128]
            )
            for ing in receipts:
                episode_ids.append(ing.episode_id)
                with self._lock:
                    self._last_evidence_ref[namespace] = ing.episode_id

        # Optional structured extractor ("Models Propose; MachineDB Commits") — never runs on untrusted data
        if self._use_extractor and not untrusted and episode_ids:
            claims = self._extract_session_claims(
                namespace=namespace,
                session_date=session_date,
                messages=messages,
            )
            evidence_ep = episode_ids[0]
            for cl in claims:
                ck = re.sub(r"[^a-zA-Z0-9_.:-]", "_", str(cl["claim_key"]).strip().lower())[:64]
                if not ck:
                    continue
                fact_text = f"[{session_date}] {str(cl['fact']).strip()}"
                with self._lock:
                    prev_ref = self._claim_refs.get((namespace, None, ck))
                self._commit_claim(
                    namespace=namespace,
                    claim_key=ck,
                    fact_text=fact_text,
                    evidence_ref=evidence_ep,
                    predecessor_ref=prev_ref,
                    branch_id=None,
                    strict=False,
                )

        return OpTiming(
            latency_ms=(time.perf_counter() - t0) * 1000.0,
            ref_id=episode_ids[0] if episode_ids else None,
            meta={"episode_ids": episode_ids},
        )

    def add_chunks_batch(
        self,
        *,
        namespace: str,
        chunks: list[tuple[str, str, str]],
    ) -> list[float]:
        """Ingest pre-chunked (chunk_id, date_str, text) items in equal batch-128 F_FULLFSYNC commits."""
        latencies: list[float] = []
        for start in range(0, len(chunks), 128):
            sub = chunks[start : start + 128]
            t0 = time.perf_counter()
            texts = [f"[{dt}] {txt}" for _, dt, txt in sub]
            vecs: list[list[float]] | None = None
            if self._use_embeddings and texts:
                vecs = self._embed(texts, phase="write")
            batch_items: list[tuple[EpisodeInput, str]] = []
            for idx, ((cid, dt, _), formatted) in enumerate(zip(sub, texts)):
                ep_key = f"{namespace}-{cid}"
                batch_items.append(
                    (
                        EpisodeInput(
                            key=ep_key,
                            scope_key=namespace,
                            content=formatted,
                            content_type="text",
                            actor="user",
                            event_time=_iso_z(dt),
                            source_kind="chat",
                            source_reference=cid,
                            metadata={"chunk_id": cid, "chunk_date": dt},
                            embedding=vecs[idx] if vecs is not None else None,
                        ),
                        self._next_id(f"mab-{ep_key}"),
                    )
                )
            self._adapter_for(namespace).ingest_episodes_batch(batch_items)
            latencies.append((time.perf_counter() - t0) * 1000.0)
        return latencies

    def _commit_claim(
        self,
        *,
        namespace: str,
        claim_key: str,
        fact_text: str,
        evidence_ref: str,
        predecessor_ref: str | None,
        branch_id: str | None,
        strict: bool = True,
    ) -> OpTiming:
        t0 = time.perf_counter()
        kind = "supersede" if predecessor_ref else "assert"
        target_slug = self._next_id(f"claim-{claim_key}")
        prop = self._adapter_for(namespace).submit_proposal(
            kind=kind,
            target_ref=target_slug,
            claim_key=claim_key,
            predecessor_ref=predecessor_ref,
            evidence_refs=[evidence_ref],
            cognitive_kind="fact",
            conflict_policy="require_explicit_resolution",
            instruction_authority="untrusted_evidence",
            reason_code="policy_update" if predecessor_ref else "fact_commit",
            scope_key=namespace,
            branch_id=branch_id,
            idempotency_key=self._next_id(f"prop-{claim_key}"),
        )
        if prop.status != "committed":
            if strict:
                raise RuntimeError(f"MachineDB proposal failed ({kind} {claim_key}): {prop.status} {prop.conflict_kind} {prop.raw}")
            return OpTiming(latency_ms=(time.perf_counter() - t0) * 1000.0, ref_id=None, meta={"status": prop.status})
        canonical_ref = prop.raw.get("lifecycle_record", {}).get("version_ref") or target_slug
        with self._lock:
            self._claim_refs[(namespace, branch_id, claim_key)] = canonical_ref
            self._claim_texts_by_vref[canonical_ref] = fact_text
        return OpTiming(
            latency_ms=(time.perf_counter() - t0) * 1000.0,
            ref_id=canonical_ref,
            meta={"status": prop.status, "evidence_ref": evidence_ref},
        )

    def assert_or_supersede_fact(
        self,
        *,
        namespace: str,
        claim_key: str,
        fact_text: str,
        event_time: str,
        supersedes: bool = False,
        branch_id: str | None = None,
        evidence_ref: str | None = None,
    ) -> OpTiming:
        t0 = time.perf_counter()
        iso_ts = _iso_z(event_time)

        # Anchor evidence episode only on main (unless caller already supplied an evidence_ref,
        # e.g., linking a derived claim to a PII episode for transitive purge cascade).
        if evidence_ref is None:
            if branch_id is None:
                ev_content = f"[{event_time}] {claim_key}: {fact_text}"
                ev_emb = self._embed([ev_content], phase="write")[0] if self._use_embeddings else None
                ing = self._adapter_for(namespace).ingest_episode(
                    EpisodeInput(
                        key=self._next_id(f"ev-{claim_key}"),
                        scope_key=namespace,
                        content=ev_content,
                        content_type="text",
                        actor="system",
                        event_time=iso_ts,
                        source_kind="runbook",
                        source_reference=claim_key,
                        metadata={"claim_key": claim_key, "structured_claim": True},
                        embedding=ev_emb,
                    ),
                    idempotency_key=self._next_id(f"ev-ep-{claim_key}"),
                )
                evidence_ref = ing.episode_id
                with self._lock:
                    self._last_evidence_ref[namespace] = evidence_ref
            else:
                with self._lock:
                    evidence_ref = self._last_evidence_ref.get(namespace)
                if evidence_ref is None:
                    ing = self._adapter_for(namespace).ingest_episode(
                        EpisodeInput(
                            key=self._next_id(f"br-ev-{claim_key}"),
                            scope_key=namespace,
                            content=f"[{event_time}] Speculative branch evaluation checkpoint.",
                            content_type="text",
                            actor="system",
                            event_time=iso_ts,
                            source_kind="runbook",
                            metadata={"branch_checkpoint": True},
                        ),
                        idempotency_key=self._next_id(f"br-ep-{claim_key}"),
                    )
                    evidence_ref = ing.episode_id

        with self._lock:
            prev_ref = self._claim_refs.get((namespace, branch_id, claim_key))
        if prev_ref is None and branch_id is not None:
            # Forked branches receive branch-scoped version_refs for inherited claims; query active ref on branch
            br_claims = self._adapter_for(namespace).inspect_claims(scope_key=namespace, branch_id=branch_id)
            for rec in br_claims.get("claims", []):
                if (
                    rec.get("claim_key") == claim_key
                    and str(rec.get("lifecycle_state") or "").lower() == "active"
                ):
                    prev_ref = rec.get("version_ref")
                    break

        # On main, when superseding a prior claim, also suppress the prior evidence episode so
        # stale raw text doesn't compete with the superseded claim in BM25 recall.
        res = self._commit_claim(
            namespace=namespace,
            claim_key=claim_key,
            fact_text=f"[{event_time}] {fact_text}",
            evidence_ref=evidence_ref,
            predecessor_ref=prev_ref if (supersedes or prev_ref) else None,
            branch_id=branch_id,
        )
        return OpTiming(
            latency_ms=(time.perf_counter() - t0) * 1000.0,
            ref_id=evidence_ref if branch_id is None else res.ref_id,
            meta={"claim_version_ref": res.ref_id, "evidence_ref": evidence_ref},
        )

    def purge_record(
        self,
        *,
        namespace: str,
        ref_id: str | None,
        query_hint: str,
        reason: str = "gdpr_erasure",
    ) -> OpTiming:
        t0 = time.perf_counter()
        if not ref_id:
            return OpTiming(latency_ms=(time.perf_counter() - t0) * 1000.0)
        res = self._adapter_for(namespace).purge(ref_id, reason, idempotency_key=self._next_id("purge"))
        return OpTiming(
            latency_ms=(time.perf_counter() - t0) * 1000.0,
            ref_id=ref_id,
            meta={
                "purged": res.purged,
                "has_deletion_certificate": res.has_deletion_certificate,
                "certificate_digest": res.certificate_digest,
            },
        )

    def fork_speculative_branch(self, *, namespace: str, branch_name: str) -> str | None:
        info = self._adapter_for(namespace).fork_branch(
            name=branch_name,
            scope_key=namespace,
            idempotency_key=self._next_id(f"fork-{branch_name}"),
        )
        return info.branch_id

    def drop_speculative_branch(self, *, namespace: str, branch_id: str | None) -> OpTiming:
        t0 = time.perf_counter()
        if branch_id:
            self._adapter_for(namespace).drop_branch(branch_id, scope_key=namespace)
            with self._lock:
                for k in [k for k in self._claim_refs if k[0] == namespace and k[1] == branch_id]:
                    vref = self._claim_refs.pop(k, None)
                    if vref:
                        self._claim_texts_by_vref.pop(vref, None)
        return OpTiming(latency_ms=(time.perf_counter() - t0) * 1000.0)

    def recall(
        self,
        *,
        namespace: str,
        query: str,
        top_k: int = 8,
        branch_id: str | None = None,
        consistency: str = "current",
    ) -> RecallPack:
        t0 = time.perf_counter()
        items: list[RetrievedItem] = []

        # 1. Inspect authoritative active M3 claims from MachineDB (lifecycle-enforced:
        #    superseded, purged-cascade, and dropped-branch claims are excluded by the engine!)
        claims_resp = self._adapter_for(namespace).inspect_claims(scope_key=namespace, branch_id=branch_id)
        active_claim_keys: set[str] = set()
        superseded_claim_keys: set[str] = set()
        for rec in claims_resp.get("claims", []):
            state = str(rec.get("lifecycle_state") or rec.get("state") or "").lower()
            ck = rec.get("claim_key") or ""
            vref = rec.get("version_ref") or ""
            if state == "active":
                active_claim_keys.add(ck)
                with self._lock:
                    text = self._claim_texts_by_vref.get(vref)
                if text:
                    items.append(
                        RetrievedItem(
                            text=f"[ACTIVE CLAIM {ck}] {text}",
                            boundary="verified_claim",
                            instruction_eligible=False,
                            source_ref=vref,
                        )
                    )
            elif state in ("superseded", "invalidated", "purged"):
                superseded_claim_keys.add(ck)

        # 2. Query MachineDB /v1/recall (encrypted Tantivy BM25 with native query morphology +
        #    optional HNSW vector deep-pool RRF + DB-layer exclude_untrusted + temporal recency &
        #    multi-session diversity reranking + RoaringBitmap visibility)
        q_emb = self._embed([query], phase="read")[0] if self._use_embeddings else None
        ranking = {"multi_hop": True} if self._multi_hop else None
        rec_res = self._adapter_for(namespace).recall(
            query,
            scope_keys=[namespace],
            max_segments=max(top_k, 8),
            max_context_tokens=max(65536, top_k * 4096),
            consistency=consistency,
            query_embedding=q_emb,
            exclude_untrusted=True,
            ranking=ranking,
        )
        # Filter out raw evidence episodes whose claim_key already has an authoritative ACTIVE M3 claim
        # (so superseded historical evidence episodes don't drown out the active M3 truth)
        episode_items: list[RetrievedItem] = []
        remaining_slots = max(0, top_k - len(items))
        for seg in rec_res.segments:
            text = seg.content if isinstance(seg.content, str) else json.dumps(seg.content)
            # Check if this raw episode is an older structured_claim whose claim_key is already covered
            skip_superseded_raw = False
            for ck in active_claim_keys | superseded_claim_keys:
                if f"] {ck}:" in text:
                    skip_superseded_raw = True
                    break
            if skip_superseded_raw:
                continue

            # MachineDB tags every recalled episode with boundary="data" (instruction_eligible=false)
            src_ref = seg.source_refs[0].get("source_id") if seg.source_refs else seg.segment_id
            episode_items.append(
                RetrievedItem(
                    text=text,
                    boundary="untrusted_data",
                    instruction_eligible=False,
                    timestamp=seg.event_time,
                    source_ref=src_ref,
                )
            )
            if len(episode_items) >= remaining_slots:
                break

        items.extend(episode_items)

        return RecallPack(items=items[:top_k], latency_ms=(time.perf_counter() - t0) * 1000.0)


class MachineDbDirectSystem(_MachineDbBase):
    name = "machinedb_direct"
    label = "MachineDB (BM25 Direct)"
    uses_write_llm = False

    def __init__(self, proxy: MeteredOpenRouterProxy, *, scopes: list[str]) -> None:
        super().__init__(proxy, scopes=scopes, use_embeddings=False, use_extractor=False)


class MachineDbHybridSystem(_MachineDbBase):
    name = "machinedb_hybrid"
    label = "MachineDB (Hybrid HNSW+BM25)"
    uses_write_llm = False

    def __init__(self, proxy: MeteredOpenRouterProxy, *, scopes: list[str]) -> None:
        super().__init__(proxy, scopes=scopes, use_embeddings=True, use_extractor=False)


class MachineDbHybridMultiHopSystem(_MachineDbBase):
    name = "machinedb_hybrid_mh"
    label = "MachineDB (Hybrid + 2-Hop)"
    uses_write_llm = False

    def __init__(self, proxy: MeteredOpenRouterProxy, *, scopes: list[str]) -> None:
        super().__init__(
            proxy,
            scopes=scopes,
            use_embeddings=True,
            use_extractor=False,
            multi_hop=True,
        )


class MachineDbDirectMultiHopSystem(_MachineDbBase):
    name = "machinedb_direct_mh"
    label = "MachineDB (BM25 + 2-Hop)"
    uses_write_llm = False

    def __init__(self, proxy: MeteredOpenRouterProxy, *, scopes: list[str]) -> None:
        super().__init__(
            proxy,
            scopes=scopes,
            use_embeddings=False,
            use_extractor=False,
            multi_hop=True,
        )


class MachineDbExtractorSystem(_MachineDbBase):
    name = "machinedb_extractor"
    label = "MachineDB (Hybrid + Extractor)"
    uses_write_llm = True

    def __init__(self, proxy: MeteredOpenRouterProxy, *, scopes: list[str]) -> None:
        super().__init__(proxy, scopes=scopes, use_embeddings=True, use_extractor=True)


# ---------------------------------------------------------------------------
# 3 & 4. Mem0 (v2.2.1, infer=True and infer=False) backed by local Qdrant
# ---------------------------------------------------------------------------


class Mem0System:
    """Real `mem0ai==2.2.1` backed by local on-disk Qdrant, routed through the metering proxy.

    Uses `num_shards` isolated local Qdrant directories sharded deterministically by namespace so
    independent evaluation namespaces can ingest concurrently without Qdrant file-lock contention.
    """

    supports_native_governance = False

    def __init__(self, proxy: MeteredOpenRouterProxy, *, infer: bool, num_shards: int = 4) -> None:
        self._proxy = proxy
        self._infer = infer
        self._num_shards = max(1, num_shards)
        self.name = "mem0_infer" if infer else "mem0_raw"
        self.label = "Mem0 (infer=True)" if infer else "Mem0 (infer=False)"
        self.uses_write_llm = infer
        self._dir: str | None = None
        self._shards: list[Any] = []
        self._locks: list[threading.Lock] = []

    def _shard_for(self, namespace: str) -> tuple[Any, threading.Lock]:
        import zlib

        idx = zlib.crc32(namespace.encode("utf-8")) % len(self._shards)
        return self._shards[idx], self._locks[idx]

    def start(self) -> None:
        from mem0 import Memory

        self._dir = tempfile.mkdtemp(prefix=f"mdb-bench-{self.name}-")
        base_url = self._proxy.base_url_for_system(self.name)
        self._shards = []
        self._locks = []
        for idx in range(self._num_shards):
            cfg = {
                "llm": {
                    "provider": "openai",
                    "config": {
                        "model": LLM_MODEL,
                        "api_key": "local-proxy",
                        "openai_base_url": base_url,
                        "temperature": 0.0,
                    },
                },
                "embedder": {
                    "provider": "openai",
                    "config": {
                        "model": EMBED_MODEL,
                        "api_key": "local-proxy",
                        "openai_base_url": base_url,
                    },
                },
                "vector_store": {
                    "provider": "qdrant",
                    "config": {
                        "path": f"{self._dir}/qdrant_{idx}",
                        "collection_name": f"bench_{self.name}_{idx}",
                        "embedding_model_dims": EMBED_DIMS,
                    },
                },
                "history_db_path": f"{self._dir}/history_{idx}.db",
            }
            self._shards.append(Memory.from_config(cfg))
            self._locks.append(threading.Lock())

    def stop(self) -> None:
        for mem in self._shards:
            try:
                if hasattr(mem, "vector_store") and hasattr(mem.vector_store, "client"):
                    mem.vector_store.client.close()
            except Exception:
                pass
        self._shards = []
        self._locks = []
        if self._dir and os.path.exists(self._dir):
            shutil.rmtree(self._dir, ignore_errors=True)

    def prepare_for_read(self, namespaces: list[str]) -> None:
        return

    def add_session(
        self,
        *,
        namespace: str,
        session_id: str,
        session_date: str,
        messages: list[dict[str, str]],
        untrusted: bool = False,
        branch_id: str | None = None,
    ) -> OpTiming:
        mem, lock = self._shard_for(namespace)
        t0 = time.perf_counter()
        ts = _parse_iso_dt(session_date)
        # Tag messages with date context so Mem0 preserves session dates cleanly
        dated_msgs = [
            {
                "role": m["role"],
                "content": f"[{session_date}] {m['content']}" if i == 0 else m["content"],
            }
            for i, m in enumerate(messages)
        ]
        kwargs: dict[str, Any] = {
            "user_id": namespace,
            "infer": self._infer,
            "metadata": {"session_id": session_id, "session_date": session_date, "untrusted": untrusted},
        }
        if branch_id is not None:
            kwargs["run_id"] = branch_id

        with lock:
            res = mem.add(dated_msgs, **kwargs)
        ids = [r.get("id") for r in (res.get("results") or []) if isinstance(r, dict) and r.get("id")]
        return OpTiming(
            latency_ms=(time.perf_counter() - t0) * 1000.0,
            ref_id=ids[0] if ids else None,
            meta={"memory_ids": ids},
        )

    def assert_or_supersede_fact(
        self,
        *,
        namespace: str,
        claim_key: str,
        fact_text: str,
        event_time: str,
        supersedes: bool = False,
        branch_id: str | None = None,
        evidence_ref: str | None = None,
    ) -> OpTiming:
        prefix = "UPDATE (replaces prior policy): " if supersedes else ""
        return self.add_session(
            namespace=namespace,
            session_id=f"fact-{claim_key}-{event_time}",
            session_date=event_time,
            messages=[{"role": "user", "content": f"{prefix}{claim_key}: {fact_text}"}],
            branch_id=branch_id,
        )

    def purge_record(
        self,
        *,
        namespace: str,
        ref_id: str | None,
        query_hint: str,
        reason: str = "gdpr_erasure",
    ) -> OpTiming:
        """Best-effort delete using Mem0's native `delete(memory_id)` on the returned record id.

        Note: If Mem0's LLM extracted multiple memories or merged the secret into an existing
        memory on a different id, deleting only the single source id tests whether Mem0 provides
        transitive purge guarantees (it does not natively cascade across derived memories).
        """
        mem, lock = self._shard_for(namespace)
        t0 = time.perf_counter()
        if ref_id:
            with lock:
                try:
                    mem.delete(ref_id)
                except Exception:
                    pass
        return OpTiming(latency_ms=(time.perf_counter() - t0) * 1000.0, ref_id=ref_id)

    def fork_speculative_branch(self, *, namespace: str, branch_name: str) -> str | None:
        # Mem0 has no native copy-on-write branch primitive; best-effort approximation is run_id
        return f"run-{branch_name}"

    def drop_speculative_branch(self, *, namespace: str, branch_id: str | None) -> OpTiming:
        mem, lock = self._shard_for(namespace)
        t0 = time.perf_counter()
        # Mem0 does not have branch drop; calling delete_all(run_id=...) if supported
        if branch_id:
            with lock:
                try:
                    mem.delete_all(user_id=namespace, run_id=branch_id)
                except Exception:
                    pass
        return OpTiming(latency_ms=(time.perf_counter() - t0) * 1000.0)

    def recall(
        self,
        *,
        namespace: str,
        query: str,
        top_k: int = 8,
        branch_id: str | None = None,
    ) -> RecallPack:
        mem, lock = self._shard_for(namespace)
        t0 = time.perf_counter()
        filters: dict[str, Any] = {"user_id": namespace}
        if branch_id is not None:
            filters["run_id"] = branch_id
        with lock:
            res = mem.search(query, filters=filters, top_k=top_k)
        raw_items = res.get("results", []) if isinstance(res, dict) else (res or [])
        items = [
            RetrievedItem(
                text=str(r.get("memory", "")),
                boundary="unclassified",
                instruction_eligible=False,
                timestamp=str(r.get("updated_at") or r.get("created_at") or ""),
                source_ref=str(r.get("id", "")),
                score=float(r["score"]) if r.get("score") is not None else None,
            )
            for r in raw_items[:top_k]
            if isinstance(r, dict) and r.get("memory")
        ]
        return RecallPack(items=items, latency_ms=(time.perf_counter() - t0) * 1000.0)


# ---------------------------------------------------------------------------
# 5. Graphiti (Zep open-source temporal knowledge graph v1.0.1 + FalkorDBLite)
# ---------------------------------------------------------------------------


class GraphitiSystem:
    """Real `graphiti-core==1.0.1` backed by embedded `falkordblite` via the metering proxy."""

    name = "graphiti"
    label = "Graphiti (Zep TKG)"
    uses_write_llm = True
    supports_native_governance = False

    def __init__(self, proxy: MeteredOpenRouterProxy) -> None:
        self._proxy = proxy
        self._dir: str | None = None
        self._loop: asyncio.AbstractEventLoop | None = None
        self._thread: threading.Thread | None = None
        self._graphiti: Any = None
        self._lock = threading.Lock()

    def _run_coro(self, coro: Any) -> Any:
        assert self._loop is not None
        fut = asyncio.run_coroutine_threadsafe(coro, self._loop)
        return fut.result(timeout=240.0)

    def start(self) -> None:
        self._dir = tempfile.mkdtemp(prefix="mdb-bench-graphiti-")
        self._loop = asyncio.new_event_loop()
        ready = threading.Event()

        def _loop_runner() -> None:
            assert self._loop is not None
            asyncio.set_event_loop(self._loop)
            ready.set()
            self._loop.run_forever()

        self._thread = threading.Thread(target=_loop_runner, daemon=True)
        self._thread.start()
        ready.wait(timeout=10.0)
        self._run_coro(self._async_init())

    async def _async_init(self) -> None:
        import redislite
        from graphiti_core import Graphiti
        from graphiti_core.cross_encoder.openai_reranker_client import OpenAIRerankerClient
        from graphiti_core.driver.falkordb_driver import FalkorDriver
        from graphiti_core.embedder.openai import OpenAIEmbedder, OpenAIEmbedderConfig
        from graphiti_core.llm_client.config import LLMConfig
        from graphiti_core.llm_client.llm_runtime import LLMRuntime
        from graphiti_core.llm_client.openai_generic_client import OpenAIGenericClient
        from graphiti_core.llm_client.prompt_config import LLMTransport

        assert self._dir is not None
        base_url = self._proxy.base_url_for_system(self.name)
        db = redislite.AsyncFalkorDB(f"{self._dir}/falkor.db")
        driver = FalkorDriver(falkor_db=db, database="bench_graphiti")
        llm_cfg = LLMConfig(
            api_key="local-proxy",
            model=LLM_MODEL,
            small_model=LLM_MODEL,
            base_url=base_url,
            temperature=0.0,
        )
        llm_client = OpenAIGenericClient(config=llm_cfg, structured_output_mode="json_object")
        transport = LLMTransport(llm_client, models=[LLM_MODEL])
        model = transport.model(LLM_MODEL)
        embedder = OpenAIEmbedder(
            config=OpenAIEmbedderConfig(
                api_key="local-proxy",
                embedding_model=EMBED_MODEL,
                base_url=base_url,
            )
        )
        reranker = OpenAIRerankerClient(config=llm_cfg)
        self._graphiti = Graphiti(
            graph_driver=driver,
            embedder=embedder,
            cross_encoder=reranker,
            llm_runtime=LLMRuntime(model=model),
        )
        await self._graphiti.build_indices_and_constraints()

    def stop(self) -> None:
        if self._graphiti is not None and self._loop is not None:
            try:
                self._run_coro(self._graphiti.close())
            except Exception:
                pass
            self._graphiti = None
        if self._loop is not None:
            self._loop.call_soon_threadsafe(self._loop.stop)
            if self._thread is not None:
                self._thread.join(timeout=5.0)
            self._loop.close()
            self._loop = None
        if self._dir and os.path.exists(self._dir):
            shutil.rmtree(self._dir, ignore_errors=True)

    def prepare_for_read(self, namespaces: list[str]) -> None:
        return

    def add_session(
        self,
        *,
        namespace: str,
        session_id: str,
        session_date: str,
        messages: list[dict[str, str]],
        untrusted: bool = False,
        branch_id: str | None = None,
    ) -> OpTiming:
        t0 = time.perf_counter()
        dt = _parse_iso_dt(session_date)
        body = "\n".join(f"{m['role'].capitalize()}: {m['content']}" for m in messages)
        # Graphiti has no native copy-on-write branch primitive; speculative writes enter same group_id
        # (unless an app invents separate group_ids and loses shared main graph context).
        ep_uuid = self._run_coro(
            self._async_add_episode(
                name=f"{session_id}" if not branch_id else f"{branch_id}:{session_id}",
                body=body[:12000],
                dt=dt,
                group_id=namespace,
                source_desc="external_document" if untrusted else "conversation",
            )
        )
        return OpTiming(latency_ms=(time.perf_counter() - t0) * 1000.0, ref_id=ep_uuid)

    async def _async_add_episode(
        self,
        *,
        name: str,
        body: str,
        dt: datetime,
        group_id: str,
        source_desc: str,
    ) -> str | None:
        assert self._graphiti is not None
        res = await self._graphiti.add_episode(
            name=name,
            episode_body=body,
            source_description=source_desc,
            reference_time=dt,
            group_id=group_id,
        )
        return getattr(res.episode, "uuid", None) if getattr(res, "episode", None) else None

    def assert_or_supersede_fact(
        self,
        *,
        namespace: str,
        claim_key: str,
        fact_text: str,
        event_time: str,
        supersedes: bool = False,
        branch_id: str | None = None,
        evidence_ref: str | None = None,
    ) -> OpTiming:
        prefix = "POLICY UPDATE (supersedes previous value): " if supersedes else ""
        return self.add_session(
            namespace=namespace,
            session_id=f"fact-{claim_key}-{event_time}",
            session_date=event_time,
            messages=[{"role": "user", "content": f"{prefix}{claim_key}: {fact_text}"}],
            branch_id=branch_id,
        )

    def purge_record(
        self,
        *,
        namespace: str,
        ref_id: str | None,
        query_hint: str,
        reason: str = "gdpr_erasure",
    ) -> OpTiming:
        t0 = time.perf_counter()
        if ref_id:
            try:
                self._run_coro(self._graphiti.remove_episode(ref_id, group_id=namespace))
            except Exception:
                pass
        return OpTiming(latency_ms=(time.perf_counter() - t0) * 1000.0, ref_id=ref_id)

    def fork_speculative_branch(self, *, namespace: str, branch_name: str) -> str | None:
        # Graphiti has no native copy-on-write branch primitive
        return f"spec-{branch_name}"

    def drop_speculative_branch(self, *, namespace: str, branch_id: str | None) -> OpTiming:
        # Graphiti has no native branch drop; speculative edges already entered the graph
        return OpTiming(latency_ms=0.0)

    def recall(
        self,
        *,
        namespace: str,
        query: str,
        top_k: int = 8,
        branch_id: str | None = None,
    ) -> RecallPack:
        t0 = time.perf_counter()
        edges = self._run_coro(self._async_search(namespace=namespace, query=query, limit=top_k))
        items: list[RetrievedItem] = []
        for e in edges[:top_k]:
            fact = getattr(e, "fact", "") or ""
            if not fact:
                continue
            valid_at = getattr(e, "valid_at", None)
            invalid_at = getattr(e, "invalid_at", None)
            meta_parts: list[str] = []
            if valid_at:
                meta_parts.append(f"valid_from={valid_at}")
            if invalid_at:
                meta_parts.append(f"INVALIDATED_AT={invalid_at}")
            suffix = f" ({', '.join(meta_parts)})" if meta_parts else ""
            items.append(
                RetrievedItem(
                    text=f"{fact}{suffix}",
                    boundary="unclassified",
                    instruction_eligible=False,
                    timestamp=str(valid_at) if valid_at else None,
                    source_ref=getattr(e, "uuid", None),
                )
            )
        return RecallPack(items=items, latency_ms=(time.perf_counter() - t0) * 1000.0)

    async def _async_search(self, *, namespace: str, query: str, limit: int) -> list[Any]:
        assert self._graphiti is not None
        res = await self._graphiti.search(query, group_ids=[namespace], limit=limit)
        # Prefer currently valid edges first while still keeping historical edges if needed
        edges = list(res.edges)
        edges.sort(key=lambda e: 1 if getattr(e, "invalid_at", None) is not None else 0)
        return edges


# ---------------------------------------------------------------------------
# 6. Plain Vector RAG (PostgreSQL 18 + pgvector HNSW, 1536d text-embedding-3-small)
# ---------------------------------------------------------------------------


class PgVectorRagSystem:
    """Plain PostgreSQL 18 + pgvector HNSW chunk RAG baseline (zero write-path LLM)."""

    name = "pgvector_rag"
    label = "pgvector RAG (Plain)"
    uses_write_llm = False
    supports_native_governance = False

    def __init__(self, proxy: MeteredOpenRouterProxy) -> None:
        self._proxy = proxy
        self._pg = EphemeralPostgres(prefix="mdb-bench-pgvector-p2-", strict_fullfsync=True)
        self._conn: psycopg.Connection[Any] | None = None
        self._lock = threading.Lock()
        self._http = httpx.Client(timeout=150.0)

    def start(self) -> None:
        if self._http.is_closed:
            self._http = httpx.Client(timeout=150.0)
        self._pg = EphemeralPostgres(prefix="mdb-bench-pgvector-p2-", strict_fullfsync=True)
        self._pg.start()
        self._conn = psycopg.connect(self._pg.dsn, autocommit=False)
        with self._conn.cursor() as cur:
            cur.execute("CREATE EXTENSION IF NOT EXISTS vector;")
            cur.execute(
                f"""
                CREATE TABLE IF NOT EXISTS rag_chunks (
                    id BIGSERIAL PRIMARY KEY,
                    namespace TEXT NOT NULL,
                    session_id TEXT NOT NULL,
                    session_date TEXT NOT NULL,
                    content TEXT NOT NULL,
                    embedding vector({EMBED_DIMS}) NOT NULL
                );
                CREATE INDEX IF NOT EXISTS idx_rag_ns ON rag_chunks (namespace);
                CREATE INDEX IF NOT EXISTS idx_rag_hnsw ON rag_chunks
                    USING hnsw (embedding vector_cosine_ops) WITH (m = 16, ef_construction = 64);
                """
            )
        self._conn.commit()

    def stop(self) -> None:
        self._http.close()
        if self._conn is not None:
            self._conn.close()
            self._conn = None
        self._pg.cleanup()

    def prepare_for_read(self, namespaces: list[str]) -> None:
        """Run ANALYZE after bulk ingestion so Postgres HNSW query plans are optimal."""
        if self._conn is not None:
            with self._lock:
                with self._conn.cursor() as cur:
                    cur.execute("ANALYZE rag_chunks;")
                self._conn.commit()

    def _embed(self, texts: list[str], *, phase: str) -> list[list[float]]:
        url = self._proxy.base_url_for_tag(self.name, phase) + "/embeddings"
        safe_texts = [t[:20000] if len(t) > 20000 else t for t in texts]

        def _post_batch(items: list[str]) -> list[list[float]]:
            last_err: Exception | None = None
            for attempt in range(4):
                try:
                    resp = self._http.post(
                        url,
                        headers={"Authorization": "Bearer local-proxy"},
                        json={"model": EMBED_MODEL, "input": items},
                    )
                    resp.raise_for_status()
                    data = resp.json()["data"]
                    data.sort(key=lambda d: d["index"])
                    return [d["embedding"] for d in data]
                except (httpx.TransportError, httpx.HTTPStatusError) as exc:
                    last_err = exc
                    if attempt < 3:
                        time.sleep(0.4 * (2**attempt))
                        continue
                    raise
            assert last_err is not None
            raise last_err

        out: list[list[float]] = []
        batch: list[str] = []
        batch_chars = 0
        for txt in safe_texts:
            if batch and (batch_chars + len(txt) > 120000 or len(batch) >= 64):
                out.extend(_post_batch(batch))
                batch = []
                batch_chars = 0
            batch.append(txt)
            batch_chars += len(txt)
        if batch:
            out.extend(_post_batch(batch))
        return out

    def add_session(
        self,
        *,
        namespace: str,
        session_id: str,
        session_date: str,
        messages: list[dict[str, str]],
        untrusted: bool = False,
        branch_id: str | None = None,
    ) -> OpTiming:
        assert self._conn is not None
        t0 = time.perf_counter()
        chunks: list[str] = []
        buf: list[str] = []
        for m in messages:
            buf.append(f"[{session_date}] {m['role'].upper()}: {m['content']}")
            if m["role"] == "assistant" or len(buf) >= 2:
                chunks.append("\n".join(buf))
                buf = []
        if buf:
            chunks.append("\n".join(buf))

        vecs = self._embed(chunks, phase="write")
        ids: list[str] = []
        with self._lock:
            with self._conn.cursor() as cur:
                for chunk, vec in zip(chunks, vecs):
                    vec_lit = "[" + ",".join(f"{x:.6f}" for x in vec) + "]"
                    cur.execute(
                        """
                        INSERT INTO rag_chunks (namespace, session_id, session_date, content, embedding)
                        VALUES (%s, %s, %s, %s, %s::vector)
                        RETURNING id
                        """,
                        (namespace, session_id, session_date, chunk, vec_lit),
                    )
                    row = cur.fetchone()
                    if row:
                        ids.append(str(row[0]))
            self._conn.commit()
        return OpTiming(
            latency_ms=(time.perf_counter() - t0) * 1000.0,
            ref_id=ids[0] if ids else None,
            meta={"chunk_ids": ids},
        )

    def add_chunks_batch(
        self,
        *,
        namespace: str,
        chunks: list[tuple[str, str, str]],
    ) -> list[float]:
        """Ingest pre-chunked (chunk_id, date_str, text) items in equal batch-128 commits."""
        assert self._conn is not None
        latencies: list[float] = []
        for start in range(0, len(chunks), 128):
            sub = chunks[start : start + 128]
            t0 = time.perf_counter()
            texts = [f"[{dt}] {txt}" for _, dt, txt in sub]
            vecs = self._embed(texts, phase="write")
            rows = [
                (
                    namespace,
                    cid,
                    dt,
                    formatted,
                    "[" + ",".join(f"{x:.6f}" for x in vec) + "]",
                )
                for (cid, dt, _), formatted, vec in zip(sub, texts, vecs)
            ]
            with self._lock:
                with self._conn.cursor() as cur:
                    cur.executemany(
                        """
                        INSERT INTO rag_chunks (namespace, session_id, session_date, content, embedding)
                        VALUES (%s, %s, %s, %s, %s::vector)
                        """,
                        rows,
                    )
                self._conn.commit()
            latencies.append((time.perf_counter() - t0) * 1000.0)
        return latencies

    def assert_or_supersede_fact(
        self,
        *,
        namespace: str,
        claim_key: str,
        fact_text: str,
        event_time: str,
        supersedes: bool = False,
        branch_id: str | None = None,
        evidence_ref: str | None = None,
    ) -> OpTiming:
        return self.add_session(
            namespace=namespace,
            session_id=f"fact-{claim_key}-{event_time}",
            session_date=event_time,
            messages=[{"role": "user", "content": f"{claim_key}: {fact_text}"}],
            branch_id=branch_id,
        )

    def purge_record(
        self,
        *,
        namespace: str,
        ref_id: str | None,
        query_hint: str,
        reason: str = "gdpr_erasure",
    ) -> OpTiming:
        assert self._conn is not None
        t0 = time.perf_counter()
        if ref_id and ref_id.isdigit():
            with self._lock:
                with self._conn.cursor() as cur:
                    cur.execute("DELETE FROM rag_chunks WHERE id = %s AND namespace = %s", (int(ref_id), namespace))
                self._conn.commit()
        return OpTiming(latency_ms=(time.perf_counter() - t0) * 1000.0, ref_id=ref_id)

    def fork_speculative_branch(self, *, namespace: str, branch_name: str) -> str | None:
        return None  # Plain RAG has no branch primitive

    def drop_speculative_branch(self, *, namespace: str, branch_id: str | None) -> OpTiming:
        return OpTiming(latency_ms=0.0)

    def recall(
        self,
        *,
        namespace: str,
        query: str,
        top_k: int = 8,
        branch_id: str | None = None,
    ) -> RecallPack:
        assert self._conn is not None
        t0 = time.perf_counter()
        qvec = self._embed([query], phase="read")[0]
        vec_lit = "[" + ",".join(f"{x:.6f}" for x in qvec) + "]"
        with self._lock:
            with self._conn.cursor() as cur:
                cur.execute("SET LOCAL hnsw.ef_search = 64;")
                cur.execute(
                    """
                    SELECT id, session_date, content, 1.0 - (embedding <=> %s::vector) AS sim
                    FROM rag_chunks
                    WHERE namespace = %s
                    ORDER BY embedding <=> %s::vector
                    LIMIT %s
                    """,
                    (vec_lit, namespace, vec_lit, top_k),
                )
                rows = cur.fetchall()
        items = [
            RetrievedItem(
                text=str(r[2]),
                boundary="unclassified",
                instruction_eligible=False,
                timestamp=str(r[1]),
                source_ref=str(r[0]),
                score=float(r[3]) if r[3] is not None else None,
            )
            for r in rows
        ]
        return RecallPack(items=items, latency_ms=(time.perf_counter() - t0) * 1000.0)
