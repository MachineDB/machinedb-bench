"""Naive PostgreSQL 18 + pgvector HNSW + GIN tsvector baseline (standard DIY RAG table)."""

from __future__ import annotations

import json
import time
import uuid
from typing import Any

import psycopg

from ..contracts import (
    BranchInfo,
    BranchMergeResult,
    EpisodeInput,
    IngestResult,
    ProposalResult,
    PurgeResult,
    RecallResult,
    RecallSegment,
)
from .postgres_common import EphemeralPostgres


class PostgresNaiveAdapter:
    """Standard 'just put it in Postgres + pgvector + tsvector' stack without DIY governance."""

    name = "postgres_naive"
    description = "PostgreSQL 18 + pgvector (HNSW) + GIN tsvector (standard RAG schema, no encryption/CoW/governance)"
    supports_native_governance = False

    def __init__(self, *, embedding_dim: int = 128, strict_fullfsync: bool = True) -> None:
        self._pg = EphemeralPostgres(prefix="mdb-bench-pg-naive-", strict_fullfsync=strict_fullfsync)
        self.data_dir = self._pg.pgdata
        self._dim = embedding_dim
        self._conn: psycopg.Connection[Any] | None = None

    def _connect(self) -> None:
        self._conn = psycopg.connect(self._pg.dsn, autocommit=False)

    def start(self) -> None:
        self._pg.start()
        self._connect()
        assert self._conn is not None
        with self._conn.cursor() as cur:
            cur.execute(
                f"""
                CREATE TABLE IF NOT EXISTS episodes (
                    episode_id TEXT PRIMARY KEY,
                    idempotency_key TEXT UNIQUE,
                    scope_key TEXT NOT NULL,
                    actor TEXT NOT NULL,
                    content_type TEXT NOT NULL,
                    content TEXT NOT NULL,
                    event_time TIMESTAMPTZ NOT NULL,
                    classification TEXT NOT NULL,
                    source_kind TEXT NOT NULL,
                    metadata JSONB NOT NULL DEFAULT '{{}}'::jsonb,
                    tsv tsvector GENERATED ALWAYS AS (to_tsvector('english', content)) STORED,
                    embedding vector({self._dim})
                );
                CREATE INDEX IF NOT EXISTS idx_ep_scope ON episodes (scope_key);
                CREATE INDEX IF NOT EXISTS idx_ep_tsv ON episodes USING GIN (tsv);
                CREATE INDEX IF NOT EXISTS idx_ep_vec_hnsw
                    ON episodes USING hnsw (embedding vector_cosine_ops)
                    WITH (m = 16, ef_construction = 64);

                -- Typical naive claims table (last-writer-wins UPSERT, no bitemporal history or quarantine)
                CREATE TABLE IF NOT EXISTS claims (
                    claim_key TEXT PRIMARY KEY,
                    scope_key TEXT NOT NULL,
                    target_ref TEXT NOT NULL,
                    cognitive_kind TEXT NOT NULL,
                    evidence_refs JSONB NOT NULL DEFAULT '[]'::jsonb,
                    updated_at TIMESTAMPTZ NOT NULL DEFAULT now()
                );

                -- Typical derived summary table (not cascade-linked to source deletes)
                CREATE TABLE IF NOT EXISTS derived_summaries (
                    summary_id TEXT PRIMARY KEY,
                    scope_key TEXT NOT NULL,
                    source_episode_id TEXT NOT NULL,
                    summary_text TEXT NOT NULL,
                    tsv tsvector GENERATED ALWAYS AS (to_tsvector('english', summary_text)) STORED
                );
                CREATE INDEX IF NOT EXISTS idx_sum_tsv ON derived_summaries USING GIN (tsv);
                """
            )
        self._conn.commit()

    def stop(self) -> None:
        if self._conn is not None:
            self._conn.close()
            self._conn = None
        self._pg.cleanup()

    def restart(self) -> float:
        if self._conn is not None:
            self._conn.close()
            self._conn = None
        ms = self._pg.restart()
        self._connect()
        return ms

    def rss_bytes(self) -> int:
        return self._pg.rss_bytes()

    def disk_bytes(self) -> int:
        return self._pg.disk_bytes()

    def ingest_episode(self, ep: EpisodeInput, *, idempotency_key: str) -> IngestResult:
        assert self._conn is not None
        t0 = time.perf_counter()
        ep_id = str(uuid.uuid4())
        text_content = ep.content if isinstance(ep.content, str) else json.dumps(ep.content)
        vec_literal = (
            "[" + ",".join(f"{x:.6f}" for x in ep.embedding) + "]"
            if ep.embedding is not None
            else None
        )
        with self._conn.cursor() as cur:
            cur.execute(
                """
                INSERT INTO episodes (
                    episode_id, idempotency_key, scope_key, actor, content_type,
                    content, event_time, classification, source_kind, metadata, embedding
                ) VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s::jsonb, %s::vector)
                ON CONFLICT (idempotency_key) DO UPDATE SET idempotency_key = EXCLUDED.idempotency_key
                RETURNING episode_id
                """,
                (
                    ep_id,
                    idempotency_key,
                    ep.scope_key,
                    ep.actor,
                    ep.content_type,
                    text_content,
                    ep.event_time,
                    ep.classification,
                    ep.source_kind,
                    json.dumps(ep.metadata),
                    vec_literal,
                ),
            )
            row = cur.fetchone()
            assert row is not None
            actual_id = str(row[0])
        self._conn.commit()
        ms = (time.perf_counter() - t0) * 1000.0
        return IngestResult(
            episode_id=actual_id,
            operation_id=actual_id,
            consistency_token=actual_id,
            latency_ms=ms,
        )

    def ingest_episodes_batch(
        self,
        items: list[tuple[EpisodeInput, str]],
    ) -> list[IngestResult]:
        assert self._conn is not None
        if not items:
            return []
        t0 = time.perf_counter()
        ids: list[str] = []
        with self._conn.cursor() as cur:
            for ep, idempotency_key in items:
                ep_id = str(uuid.uuid4())
                text_content = ep.content if isinstance(ep.content, str) else json.dumps(ep.content)
                vec_literal = (
                    "[" + ",".join(f"{x:.6f}" for x in ep.embedding) + "]"
                    if ep.embedding is not None
                    else None
                )
                cur.execute(
                    """
                    INSERT INTO episodes (
                        episode_id, idempotency_key, scope_key, actor, content_type,
                        content, event_time, classification, source_kind, metadata, embedding
                    ) VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s::jsonb, %s::vector)
                    ON CONFLICT (idempotency_key) DO UPDATE SET idempotency_key = EXCLUDED.idempotency_key
                    RETURNING episode_id
                    """,
                    (
                        ep_id,
                        idempotency_key,
                        ep.scope_key,
                        ep.actor,
                        ep.content_type,
                        text_content,
                        ep.event_time,
                        ep.classification,
                        ep.source_kind,
                        json.dumps(ep.metadata),
                        vec_literal,
                    ),
                )
                row = cur.fetchone()
                assert row is not None
                ids.append(str(row[0]))
        self._conn.commit()
        per_item_ms = ((time.perf_counter() - t0) * 1000.0) / len(items)
        return [
            IngestResult(
                episode_id=actual_id,
                operation_id=actual_id,
                consistency_token=actual_id,
                latency_ms=per_item_ms,
            )
            for actual_id in ids
        ]

    def recall(
        self,
        query: str,
        *,
        scope_keys: list[str],
        max_segments: int = 8,
        max_context_tokens: int = 2048,
        consistency: str = "eventual",
        read_after: str | None = None,
        read_purpose: str | None = None,
        max_classification: str | None = None,
        release_mode: str | None = None,
        max_release_bytes: int | None = None,
        redact_fields: list[str] | None = None,
        branch_id: str | None = None,
        query_embedding: list[float] | None = None,
    ) -> RecallResult:
        assert self._conn is not None
        t0 = time.perf_counter()
        with self._conn.cursor() as cur:
            if query_embedding is not None:
                vec_literal = "[" + ",".join(f"{x:.6f}" for x in query_embedding) + "]"
                cur.execute(
                    """
                    SELECT episode_id, content, content_type, classification
                    FROM episodes
                    WHERE scope_key = ANY(%s) AND embedding IS NOT NULL
                    ORDER BY embedding <=> %s::vector
                    LIMIT %s
                    """,
                    (scope_keys, vec_literal, max_segments),
                )
            else:
                cur.execute(
                    """
                    SELECT episode_id, content, content_type, classification
                    FROM episodes
                    WHERE scope_key = ANY(%s)
                      AND tsv @@ plainto_tsquery('english', %s)
                    ORDER BY ts_rank_cd(tsv, plainto_tsquery('english', %s)) DESC
                    LIMIT %s
                    """,
                    (scope_keys, query, query, max_segments),
                )
            rows = cur.fetchall()
        ms = (time.perf_counter() - t0) * 1000.0
        segs: list[RecallSegment] = []
        for ep_id, content, content_type, cls in rows:
            parsed = json.loads(content) if content_type == "json" else content
            segs.append(
                RecallSegment(
                    segment_id=ep_id,
                    content=parsed,
                    boundary="data",
                    classification=cls,
                    source_refs=[{"source_id": ep_id, "source_version": "unversioned"}],
                )
            )
        return RecallResult(segments=segs, latency_ms=ms)

    def submit_proposal(
        self,
        *,
        kind: str,
        target_ref: str,
        claim_key: str | None = None,
        predecessor_ref: str | None = None,
        evidence_refs: list[str] | None = None,
        cognitive_kind: str = "fact",
        conflict_policy: str = "require_explicit_resolution",
        instruction_authority: str = "untrusted_evidence",
        approval_ref: str | None = None,
        reason_code: str | None = None,
        derived_impact_refs: list[str] | None = None,
        scope_key: str = "default",
        branch_id: str | None = None,
        idempotency_key: str | None = None,
    ) -> ProposalResult:
        """Naive Postgres simply UPSERTs (silent last-writer-wins) and never quarantines instructions."""
        assert self._conn is not None
        t0 = time.perf_counter()
        pid = str(uuid.uuid4())
        key = claim_key or target_ref
        with self._conn.cursor() as cur:
            if kind in ("assert", "supersede", "promote_instruction"):
                cur.execute(
                    """
                    INSERT INTO claims (claim_key, scope_key, target_ref, cognitive_kind, evidence_refs)
                    VALUES (%s, %s, %s, %s, %s::jsonb)
                    ON CONFLICT (claim_key) DO UPDATE SET
                        target_ref = EXCLUDED.target_ref,
                        cognitive_kind = EXCLUDED.cognitive_kind,
                        evidence_refs = EXCLUDED.evidence_refs,
                        updated_at = now()
                    """,
                    (key, scope_key, target_ref, cognitive_kind, json.dumps(evidence_refs or [])),
                )
                # Naive pipeline also materializes an unlinked derived summary row
                if evidence_refs:
                    cur.execute(
                        """
                        INSERT INTO derived_summaries (summary_id, scope_key, source_episode_id, summary_text)
                        VALUES (%s, %s, %s, %s)
                        ON CONFLICT (summary_id) DO NOTHING
                        """,
                        (f"sum-{target_ref}", scope_key, evidence_refs[0], f"Derived claim {key}: {target_ref}"),
                    )
            elif kind in ("retract", "invalidate", "suppress"):
                cur.execute("DELETE FROM claims WHERE claim_key = %s OR target_ref = %s", (key, target_ref))
        self._conn.commit()
        ms = (time.perf_counter() - t0) * 1000.0
        # Naive implementation silently commits everything (no quarantine, no conflict check!)
        return ProposalResult(proposal_id=pid, status="committed", latency_ms=ms)

    def inspect_claims(self, *, scope_key: str = "default", branch_id: str | None = None) -> dict[str, Any]:
        assert self._conn is not None
        with self._conn.cursor() as cur:
            cur.execute(
                "SELECT claim_key, target_ref, cognitive_kind, evidence_refs FROM claims WHERE scope_key = %s",
                (scope_key,),
            )
            rows = cur.fetchall()
        claims = [
            {
                "claim_key": r[0],
                "version_ref": r[1],
                "cognitive_kind": r[2],
                "lifecycle_state": "active",
                "resolution_status": "accepted",
                "evidence_refs": r[3],
            }
            for r in rows
        ]
        return {"scope_key": scope_key, "branch_id": "main", "claims": claims, "conflicts": []}

    def explain_target(self, target_id: str, *, version_ref: str | None = None) -> dict[str, Any]:
        return {"supported": False, "error": "no_native_lineage"}

    def suppress(self, target_ref: str, reason_code: str, *, idempotency_key: str) -> dict[str, Any]:
        assert self._conn is not None
        with self._conn.cursor() as cur:
            cur.execute("DELETE FROM episodes WHERE episode_id = %s", (target_ref,))
        self._conn.commit()
        return {"state": "deleted_in_place"}

    def invalidate(self, target_ref: str, reason_code: str, *, idempotency_key: str) -> dict[str, Any]:
        return self.suppress(target_ref, reason_code, idempotency_key=idempotency_key)

    def purge(self, target_ref: str, reason_code: str, *, idempotency_key: str) -> PurgeResult:
        """Standard DELETE FROM episodes — leaves derived summaries intact and emits no deletion certificate."""
        assert self._conn is not None
        t0 = time.perf_counter()
        with self._conn.cursor() as cur:
            cur.execute("DELETE FROM episodes WHERE episode_id = %s", (target_ref,))
        self._conn.commit()
        ms = (time.perf_counter() - t0) * 1000.0
        return PurgeResult(
            operation_id=str(uuid.uuid4()),
            purged=True,
            has_deletion_certificate=False,
            certificate_digest=None,
            latency_ms=ms,
        )

    def fork_branch(
        self,
        *,
        name: str,
        scope_key: str = "default",
        parent_branch_id: str | None = None,
        idempotency_key: str | None = None,
    ) -> BranchInfo:
        return BranchInfo(branch_id="main", name="main", parent_branch_id=None, status="unsupported", latency_ms=0.0)

    def diff_branch(self, branch_id: str, *, scope_key: str = "default") -> dict[str, Any]:
        return {"supported": False}

    def merge_branch(
        self,
        branch_id: str,
        *,
        scope_key: str = "default",
        conflict_policy: str = "require_explicit_resolution",
        reason_code: str | None = None,
        idempotency_key: str | None = None,
    ) -> BranchMergeResult:
        return BranchMergeResult(branch_id=branch_id, status="unsupported", merged_proposals=0, conflict_count=0, latency_ms=0.0)

    def drop_branch(self, branch_id: str, *, scope_key: str = "default") -> dict[str, Any]:
        return {"supported": False}

    def snapshot_backup(self, backup_path: str) -> float:
        if self._conn is not None:
            self._conn.close()
            self._conn = None
        ms = self._pg.snapshot_backup(backup_path)
        self._connect()
        return ms

    def restore_backup(self, backup_path: str) -> float:
        if self._conn is not None:
            self._conn.close()
            self._conn = None
        ms = self._pg.restore_backup(backup_path)
        self._connect()
        return ms
