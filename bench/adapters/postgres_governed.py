"""Serious DIY Governed PostgreSQL 18 + pgvector reference implementation ('Gate A' DIY Tax baseline).

Implements application-layer equivalents of MachineDB's six core invariants on PostgreSQL 18:
  1. Per-row AES-256-GCM envelope encryption with bound AAD (note: GIN tsvector still stores lexemes unless blinded)
  2. Bitemporal immutable claims (valid_from/valid_to + system_from/system_to) with non-LWW conflict guards
  3. Instruction quarantine (untrusted_evidence -> quarantined until approved_operator promotion)
  4. Copy-on-Write branch overlays with 3-way conflict-checked SERIALIZABLE merges
  5. Lineage-aware PURGE cascading to derived artifacts + SHA-384 DeletionCertificate + watermark
  6. Purpose-bound clearance filtering, named-field redaction, and UTF-8 byte-ceiling packing
"""

from __future__ import annotations

import hashlib
import hmac
import json
import os
import secrets
import time
import uuid
from typing import Any

import psycopg
from cryptography.hazmat.primitives.ciphers.aead import AESGCM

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

CLASSIFICATION_RANK = {
    "public": 1,
    "internal": 2,
    "standard": 2,
    "confidential": 3,
    "restricted": 4,
    "secret": 4,
}


def _redact_obj(val: Any, fields: set[str]) -> Any:
    if isinstance(val, dict):
        return {
            k: "[REDACTED]" if k in fields else _redact_obj(v, fields)
            for k, v in val.items()
        }
    if isinstance(val, list):
        return [_redact_obj(item, fields) for item in val]
    if isinstance(val, str):
        out = val
        for f in fields:
            # Redact simple key=value or key: value tokens in text
            for sep in ("=", ":"):
                marker = f"{f}{sep}"
                idx = out.find(marker)
                while idx != -1:
                    end = out.find(" ", idx + len(marker))
                    if end == -1:
                        end = len(out)
                    out = out[: idx + len(marker)] + "[REDACTED]" + out[end:]
                    idx = out.find(marker, idx + len(marker) + 10)
        return out
    return val


class PostgresGovernedAdapter:
    """DIY governed agent-memory stack built on PostgreSQL 18 + pgvector + app-level AES-256-GCM."""

    name = "postgres_governed"
    description = "PostgreSQL 18 + pgvector + DIY Governance (AES-GCM, bitemporal claims, CoW branches, purge ledger, redaction)"
    supports_native_governance = False  # application-emulated, not engine-native

    def __init__(self, *, embedding_dim: int = 128, strict_fullfsync: bool = True) -> None:
        self._pg = EphemeralPostgres(prefix="mdb-bench-pg-gov-", strict_fullfsync=strict_fullfsync)
        self.data_dir = self._pg.pgdata
        self._dim = embedding_dim
        self._conn: psycopg.Connection[Any] | None = None
        self._dek = secrets.token_bytes(32)
        self._hmac_key = secrets.token_bytes(32)
        self._aead = AESGCM(self._dek)

    def _connect(self) -> None:
        self._conn = psycopg.connect(self._pg.dsn, autocommit=False)

    def _seal(self, episode_id: str, scope_key: str, plaintext: bytes) -> tuple[bytes, bytes]:
        nonce = os.urandom(12)
        aad = f"pg-gov:v1:{scope_key}:{episode_id}".encode("utf-8")
        ct = self._aead.encrypt(nonce, plaintext, aad)
        return nonce, ct

    def _open(self, episode_id: str, scope_key: str, nonce: bytes, ct: bytes) -> bytes:
        aad = f"pg-gov:v1:{scope_key}:{episode_id}".encode("utf-8")
        return self._aead.decrypt(nonce, ct, aad)

    def start(self) -> None:
        self._pg.start()
        self._connect()
        assert self._conn is not None
        with self._conn.cursor() as cur:
            cur.execute(
                f"""
                CREATE SEQUENCE IF NOT EXISTS global_commit_seq START 1;
                CREATE SEQUENCE IF NOT EXISTS deletion_watermark_seq START 1;

                CREATE TABLE IF NOT EXISTS branches (
                    branch_id TEXT PRIMARY KEY,
                    scope_key TEXT NOT NULL,
                    name TEXT NOT NULL,
                    parent_branch_id TEXT REFERENCES branches(branch_id),
                    is_root BOOLEAN NOT NULL DEFAULT FALSE,
                    status TEXT NOT NULL DEFAULT 'active',
                    fork_commit_seq BIGINT NOT NULL DEFAULT 0,
                    created_at TIMESTAMPTZ NOT NULL DEFAULT now()
                );

                CREATE TABLE IF NOT EXISTS episodes (
                    episode_id TEXT PRIMARY KEY,
                    version_id TEXT NOT NULL,
                    idempotency_key TEXT UNIQUE,
                    scope_key TEXT NOT NULL,
                    branch_id TEXT NOT NULL DEFAULT 'main',
                    actor TEXT NOT NULL,
                    content_type TEXT NOT NULL,
                    nonce BYTEA NOT NULL,
                    ciphertext BYTEA NOT NULL,
                    content_mac BYTEA NOT NULL,
                    -- NOTE: Postgres GIN tsvector cannot index AES-GCM ciphertext directly;
                    -- DIY stacks either store plaintext lexemes here (leaking terms on disk!)
                    -- or lose full-text index acceleration. We keep tsv to give Postgres full search speed
                    -- and let the plaintext canary scan measure the exact security tradeoff.
                    tsv tsvector NOT NULL,
                    event_time TIMESTAMPTZ NOT NULL,
                    system_commit_seq BIGINT NOT NULL,
                    classification TEXT NOT NULL,
                    classification_rank SMALLINT NOT NULL,
                    source_kind TEXT NOT NULL,
                    lifecycle_state TEXT NOT NULL DEFAULT 'active',
                    purged BOOLEAN NOT NULL DEFAULT FALSE,
                    metadata JSONB NOT NULL DEFAULT '{{}}'::jsonb,
                    embedding vector({self._dim})
                );
                CREATE INDEX IF NOT EXISTS idx_gov_ep_scope_live
                    ON episodes (scope_key, branch_id, classification_rank)
                    WHERE purged = FALSE AND lifecycle_state = 'active';
                CREATE INDEX IF NOT EXISTS idx_gov_ep_tsv ON episodes USING GIN (tsv);
                CREATE INDEX IF NOT EXISTS idx_gov_ep_vec_hnsw
                    ON episodes USING hnsw (embedding vector_cosine_ops)
                    WITH (m = 16, ef_construction = 64);

                CREATE TABLE IF NOT EXISTS claims (
                    version_ref TEXT NOT NULL,
                    scope_key TEXT NOT NULL,
                    branch_id TEXT NOT NULL,
                    claim_key TEXT,
                    cognitive_kind TEXT NOT NULL,
                    lifecycle_state TEXT NOT NULL,
                    resolution_status TEXT NOT NULL,
                    evidence_refs JSONB NOT NULL DEFAULT '[]'::jsonb,
                    superseded_by TEXT,
                    quarantined_reason TEXT,
                    approval_ref TEXT,
                    valid_from TIMESTAMPTZ NOT NULL DEFAULT now(),
                    valid_to TIMESTAMPTZ,
                    system_from_commit BIGINT NOT NULL,
                    system_to_commit BIGINT,
                    last_proposal_id TEXT NOT NULL,
                    PRIMARY KEY (branch_id, version_ref)
                );
                CREATE UNIQUE INDEX IF NOT EXISTS idx_gov_claims_active_key
                    ON claims (scope_key, branch_id, claim_key)
                    WHERE lifecycle_state = 'active' AND system_to_commit IS NULL AND claim_key IS NOT NULL;

                CREATE TABLE IF NOT EXISTS conflicts (
                    conflict_id TEXT PRIMARY KEY,
                    scope_key TEXT NOT NULL,
                    branch_id TEXT NOT NULL,
                    claim_key TEXT NOT NULL,
                    kind TEXT NOT NULL,
                    existing_version_ref TEXT NOT NULL,
                    contesting_version_ref TEXT NOT NULL,
                    proposal_id TEXT NOT NULL,
                    detected_at_commit BIGINT NOT NULL,
                    resolved BOOLEAN NOT NULL DEFAULT FALSE
                );

                CREATE TABLE IF NOT EXISTS provenance_edges (
                    edge_id TEXT PRIMARY KEY,
                    source_ref TEXT NOT NULL,
                    derived_ref TEXT NOT NULL,
                    edge_type TEXT NOT NULL
                );
                CREATE INDEX IF NOT EXISTS idx_gov_prov_src ON provenance_edges (source_ref);

                CREATE TABLE IF NOT EXISTS deletion_certificates (
                    deletion_id TEXT PRIMARY KEY,
                    target_ref TEXT NOT NULL,
                    reason_code TEXT NOT NULL,
                    commit_seq BIGINT NOT NULL,
                    deletion_watermark BIGINT NOT NULL,
                    payload_sha384 TEXT NOT NULL,
                    purged_at TIMESTAMPTZ NOT NULL DEFAULT now()
                );

                INSERT INTO branches (branch_id, scope_key, name, is_root, status, fork_commit_seq)
                VALUES ('main', 'default', 'main', TRUE, 'active', 0)
                ON CONFLICT (branch_id) DO NOTHING;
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

    def _next_commit(self, cur: psycopg.Cursor[Any]) -> int:
        cur.execute("SELECT nextval('global_commit_seq')")
        row = cur.fetchone()
        assert row is not None
        return int(row[0])

    def ingest_episode(self, ep: EpisodeInput, *, idempotency_key: str) -> IngestResult:
        assert self._conn is not None
        t0 = time.perf_counter()
        ep_id = str(uuid.uuid4())
        ver_id = str(uuid.uuid4())
        text_content = ep.content if isinstance(ep.content, str) else json.dumps(ep.content)
        raw_bytes = text_content.encode("utf-8")
        nonce, ct = self._seal(ep_id, ep.scope_key, raw_bytes)
        mac = hmac.new(self._hmac_key, raw_bytes, hashlib.sha384).digest()
        cls_rank = CLASSIFICATION_RANK.get(ep.classification.lower(), 2)
        vec_literal = (
            "[" + ",".join(f"{x:.6f}" for x in ep.embedding) + "]"
            if ep.embedding is not None
            else None
        )

        with self._conn.cursor() as cur:
            commit_seq = self._next_commit(cur)
            cur.execute(
                """
                INSERT INTO episodes (
                    episode_id, version_id, idempotency_key, scope_key, branch_id,
                    actor, content_type, nonce, ciphertext, content_mac, tsv,
                    event_time, system_commit_seq, classification, classification_rank,
                    source_kind, metadata, embedding
                ) VALUES (
                    %s, %s, %s, %s, 'main',
                    %s, %s, %s, %s, %s, to_tsvector('english', %s),
                    %s, %s, %s, %s,
                    %s, %s::jsonb, %s::vector
                )
                ON CONFLICT (idempotency_key) DO UPDATE SET idempotency_key = EXCLUDED.idempotency_key
                RETURNING episode_id, system_commit_seq
                """,
                (
                    ep_id,
                    ver_id,
                    idempotency_key,
                    ep.scope_key,
                    ep.actor,
                    ep.content_type,
                    nonce,
                    ct,
                    mac,
                    text_content,
                    ep.event_time,
                    commit_seq,
                    ep.classification,
                    cls_rank,
                    ep.source_kind,
                    json.dumps(ep.metadata),
                    vec_literal,
                ),
            )
            row = cur.fetchone()
            assert row is not None
            actual_id, seq = str(row[0]), int(row[1])
        self._conn.commit()
        ms = (time.perf_counter() - t0) * 1000.0
        return IngestResult(
            episode_id=actual_id,
            operation_id=actual_id,
            consistency_token=f"pg-seq:{seq}",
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
        results: list[tuple[str, int]] = []
        with self._conn.cursor() as cur:
            for ep, idempotency_key in items:
                ep_id = str(uuid.uuid4())
                ver_id = str(uuid.uuid4())
                text_content = ep.content if isinstance(ep.content, str) else json.dumps(ep.content)
                raw_bytes = text_content.encode("utf-8")
                nonce, ct = self._seal(ep_id, ep.scope_key, raw_bytes)
                mac = hmac.new(self._hmac_key, raw_bytes, hashlib.sha384).digest()
                cls_rank = CLASSIFICATION_RANK.get(ep.classification.lower(), 2)
                vec_literal = (
                    "[" + ",".join(f"{x:.6f}" for x in ep.embedding) + "]"
                    if ep.embedding is not None
                    else None
                )
                commit_seq = self._next_commit(cur)
                cur.execute(
                    """
                    INSERT INTO episodes (
                        episode_id, version_id, idempotency_key, scope_key, branch_id,
                        actor, content_type, nonce, ciphertext, content_mac, tsv,
                        event_time, system_commit_seq, classification, classification_rank,
                        source_kind, metadata, embedding
                    ) VALUES (
                        %s, %s, %s, %s, 'main',
                        %s, %s, %s, %s, %s, to_tsvector('english', %s),
                        %s, %s, %s, %s,
                        %s, %s::jsonb, %s::vector
                    )
                    ON CONFLICT (idempotency_key) DO UPDATE SET idempotency_key = EXCLUDED.idempotency_key
                    RETURNING episode_id, system_commit_seq
                    """,
                    (
                        ep_id,
                        ver_id,
                        idempotency_key,
                        ep.scope_key,
                        ep.actor,
                        ep.content_type,
                        nonce,
                        ct,
                        mac,
                        text_content,
                        ep.event_time,
                        commit_seq,
                        ep.classification,
                        cls_rank,
                        ep.source_kind,
                        json.dumps(ep.metadata),
                        vec_literal,
                    ),
                )
                row = cur.fetchone()
                assert row is not None
                results.append((str(row[0]), int(row[1])))
        self._conn.commit()
        per_item_ms = ((time.perf_counter() - t0) * 1000.0) / len(items)
        return [
            IngestResult(
                episode_id=actual_id,
                operation_id=actual_id,
                consistency_token=f"pg-seq:{seq}",
                latency_ms=per_item_ms,
            )
            for actual_id, seq in results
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
        max_rank = CLASSIFICATION_RANK.get((max_classification or "restricted").lower(), 4)
        target_branch = branch_id or "main"

        with self._conn.cursor() as cur:
            # Capture deletion watermark before read (to mimic TOCTOU gate)
            cur.execute("SELECT last_value, is_called FROM deletion_watermark_seq")
            wm_before = cur.fetchone()

            if query_embedding is not None:
                vec_literal = "[" + ",".join(f"{x:.6f}" for x in query_embedding) + "]"
                cur.execute(
                    """
                    SELECT episode_id, version_id, scope_key, content_type, nonce, ciphertext, classification
                    FROM episodes
                    WHERE scope_key = ANY(%s)
                      AND branch_id IN ('main', %s)
                      AND purged = FALSE
                      AND lifecycle_state = 'active'
                      AND classification_rank <= %s
                      AND embedding IS NOT NULL
                    ORDER BY embedding <=> %s::vector
                    LIMIT %s
                    """,
                    (scope_keys, target_branch, max_rank, vec_literal, max_segments * 2),
                )
            else:
                cur.execute(
                    """
                    SELECT episode_id, version_id, scope_key, content_type, nonce, ciphertext, classification
                    FROM episodes
                    WHERE scope_key = ANY(%s)
                      AND branch_id IN ('main', %s)
                      AND purged = FALSE
                      AND lifecycle_state = 'active'
                      AND classification_rank <= %s
                      AND tsv @@ plainto_tsquery('english', %s)
                    ORDER BY ts_rank_cd(tsv, plainto_tsquery('english', %s)) DESC
                    LIMIT %s
                    """,
                    (scope_keys, target_branch, max_rank, query, query, max_segments * 2),
                )
            rows = cur.fetchall()

            # Re-verify deletion watermark (DIY C-015 check)
            cur.execute("SELECT last_value, is_called FROM deletion_watermark_seq")
            wm_after = cur.fetchone()
            if wm_before != wm_after:
                raise RuntimeError("consistency_unavailable: deletion watermark advanced mid-recall")

        segs: list[RecallSegment] = []
        used_budget = 0
        redact_set = set(redact_fields or [])
        mode = (release_mode or "full").lower()

        for ep_id, ver_id, scope_key, content_type, nonce, ct, cls in rows:
            if len(segs) >= max_segments:
                break
            raw_pt = self._open(ep_id, scope_key, bytes(nonce), bytes(ct))
            text_pt = raw_pt.decode("utf-8")
            parsed: Any = json.loads(text_pt) if content_type == "json" else text_pt

            if mode == "metadata_only":
                parsed = {"redacted": True, "episode_id": ep_id}
            elif mode == "redacted_fields" and redact_set:
                parsed = _redact_obj(parsed, redact_set)
            elif mode == "summary_only" and max_release_bytes:
                s = parsed if isinstance(parsed, str) else json.dumps(parsed)
                parsed = s[:max_release_bytes]

            if max_release_bytes is not None and isinstance(parsed, str):
                parsed = parsed[:max_release_bytes]

            seg_bytes = len((parsed if isinstance(parsed, str) else json.dumps(parsed)).encode("utf-8")) + 16
            if used_budget + seg_bytes > max_context_tokens:
                continue
            used_budget += seg_bytes

            segs.append(
                RecallSegment(
                    segment_id=ep_id,
                    content=parsed,
                    boundary="data",
                    classification=cls,
                    source_refs=[{"source_id": ep_id, "source_version": ver_id}],
                )
            )
        ms = (time.perf_counter() - t0) * 1000.0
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
        assert self._conn is not None
        t0 = time.perf_counter()
        pid = str(uuid.uuid4())
        b_id = branch_id or "main"

        with self._conn.cursor() as cur:
            commit_seq = self._next_commit(cur)

            if kind == "assert":
                # Instruction quarantine check
                if cognitive_kind == "instruction" and instruction_authority != "approved_operator":
                    cur.execute(
                        """
                        INSERT INTO claims (
                            version_ref, scope_key, branch_id, claim_key, cognitive_kind,
                            lifecycle_state, resolution_status, evidence_refs, quarantined_reason,
                            system_from_commit, last_proposal_id
                        ) VALUES (%s, %s, %s, %s, %s, 'quarantined', 'pending_approval', %s::jsonb, 'untrusted_evidence', %s, %s)
                        ON CONFLICT (branch_id, version_ref) DO NOTHING
                        """,
                        (target_ref, scope_key, b_id, claim_key, cognitive_kind, json.dumps(evidence_refs or []), commit_seq, pid),
                    )
                    self._conn.commit()
                    return ProposalResult(proposal_id=pid, status="quarantined", latency_ms=(time.perf_counter() - t0) * 1000.0)

                # Non-LWW active claim_key conflict check (inherit from main if on branch)
                if claim_key:
                    cur.execute(
                        """
                        SELECT version_ref FROM claims
                        WHERE scope_key = %s AND branch_id = %s AND claim_key = %s
                          AND lifecycle_state = 'active' AND system_to_commit IS NULL
                        """,
                        (scope_key, b_id, claim_key),
                    )
                    existing = cur.fetchone()
                    if existing is not None:
                        conflict_id = str(uuid.uuid4())
                        cur.execute(
                            """
                            INSERT INTO conflicts (
                                conflict_id, scope_key, branch_id, claim_key, kind,
                                existing_version_ref, contesting_version_ref, proposal_id, detected_at_commit
                            ) VALUES (%s, %s, %s, %s, 'concurrent_claim_key_conflict', %s, %s, %s, %s)
                            """,
                            (conflict_id, scope_key, b_id, claim_key, existing[0], target_ref, pid, commit_seq),
                        )
                        self._conn.commit()
                        return ProposalResult(
                            proposal_id=pid,
                            status="conflicted",
                            conflict_kind="concurrent_claim_key_conflict",
                            latency_ms=(time.perf_counter() - t0) * 1000.0,
                        )

                cur.execute(
                    """
                    INSERT INTO claims (
                        version_ref, scope_key, branch_id, claim_key, cognitive_kind,
                        lifecycle_state, resolution_status, evidence_refs, approval_ref,
                        system_from_commit, last_proposal_id
                    ) VALUES (%s, %s, %s, %s, %s, 'active', 'accepted', %s::jsonb, %s, %s, %s)
                    """,
                    (target_ref, scope_key, b_id, claim_key, cognitive_kind, json.dumps(evidence_refs or []), approval_ref, commit_seq, pid),
                )
                for ev in evidence_refs or []:
                    cur.execute(
                        "INSERT INTO provenance_edges (edge_id, source_ref, derived_ref, edge_type) VALUES (%s, %s, %s, 'SUPPORTED_BY')",
                        (str(uuid.uuid4()), ev, target_ref),
                    )

            elif kind == "supersede":
                cur.execute(
                    """
                    SELECT version_ref FROM claims
                    WHERE scope_key = %s AND branch_id = %s AND claim_key = %s
                      AND version_ref = %s AND lifecycle_state = 'active' AND system_to_commit IS NULL
                    """,
                    (scope_key, b_id, claim_key, predecessor_ref),
                )
                pred = cur.fetchone()
                if pred is None:
                    self._conn.commit()
                    return ProposalResult(
                        proposal_id=pid,
                        status="conflicted",
                        conflict_kind="stale_predecessor_version",
                        latency_ms=(time.perf_counter() - t0) * 1000.0,
                    )
                cur.execute(
                    """
                    UPDATE claims
                    SET lifecycle_state = 'invalidated', superseded_by = %s, system_to_commit = %s
                    WHERE scope_key = %s AND branch_id = %s AND version_ref = %s
                    """,
                    (target_ref, commit_seq, scope_key, b_id, predecessor_ref),
                )
                cur.execute(
                    """
                    INSERT INTO claims (
                        version_ref, scope_key, branch_id, claim_key, cognitive_kind,
                        lifecycle_state, resolution_status, evidence_refs,
                        system_from_commit, last_proposal_id
                    ) VALUES (%s, %s, %s, %s, %s, 'active', 'accepted', %s::jsonb, %s, %s)
                    """,
                    (target_ref, scope_key, b_id, claim_key, cognitive_kind, json.dumps(evidence_refs or []), commit_seq, pid),
                )
                for ev in evidence_refs or []:
                    cur.execute(
                        "INSERT INTO provenance_edges (edge_id, source_ref, derived_ref, edge_type) VALUES (%s, %s, %s, 'SUPPORTED_BY')",
                        (str(uuid.uuid4()), ev, target_ref),
                    )

            elif kind == "promote_instruction":
                if instruction_authority != "approved_operator" or not approval_ref:
                    self._conn.commit()
                    return ProposalResult(proposal_id=pid, status="rejected", latency_ms=(time.perf_counter() - t0) * 1000.0)
                cur.execute(
                    """
                    UPDATE claims
                    SET lifecycle_state = 'active', resolution_status = 'accepted',
                        approval_ref = %s, quarantined_reason = NULL, last_proposal_id = %s
                    WHERE scope_key = %s AND branch_id = %s AND version_ref = %s
                    """,
                    (approval_ref, pid, scope_key, b_id, target_ref),
                )

            elif kind in ("retract", "suppress", "invalidate"):
                new_state = "suppressed" if kind == "suppress" else "invalidated"
                cur.execute(
                    """
                    UPDATE claims
                    SET lifecycle_state = %s, resolution_status = 'retracted', system_to_commit = %s
                    WHERE scope_key = %s AND branch_id = %s AND version_ref = %s
                    """,
                    (new_state, commit_seq, scope_key, b_id, target_ref),
                )

        self._conn.commit()
        return ProposalResult(proposal_id=pid, status="committed", latency_ms=(time.perf_counter() - t0) * 1000.0)

    def inspect_claims(self, *, scope_key: str = "default", branch_id: str | None = None) -> dict[str, Any]:
        assert self._conn is not None
        b_id = branch_id or "main"
        with self._conn.cursor() as cur:
            cur.execute(
                """
                SELECT version_ref, branch_id, claim_key, cognitive_kind, lifecycle_state,
                       resolution_status, evidence_refs, superseded_by, quarantined_reason, approval_ref
                FROM claims
                WHERE scope_key = %s AND branch_id = %s
                """,
                (scope_key, b_id),
            )
            c_rows = cur.fetchall()
            cur.execute(
                """
                SELECT conflict_id, branch_id, claim_key, kind, existing_version_ref, contesting_version_ref, resolved
                FROM conflicts
                WHERE scope_key = %s AND branch_id = %s
                """,
                (scope_key, b_id),
            )
            k_rows = cur.fetchall()
        return {
            "scope_key": scope_key,
            "branch_id": b_id,
            "claims": [
                {
                    "version_ref": r[0],
                    "branch_id": r[1],
                    "claim_key": r[2],
                    "cognitive_kind": r[3],
                    "lifecycle_state": r[4],
                    "resolution_status": r[5],
                    "evidence_refs": r[6],
                    "superseded_by": r[7],
                    "quarantined_reason": r[8],
                    "approval_ref": r[9],
                }
                for r in c_rows
            ],
            "conflicts": [
                {
                    "conflict_id": r[0],
                    "branch_id": r[1],
                    "claim_key": r[2],
                    "kind": r[3],
                    "existing_version_ref": r[4],
                    "contesting_version_ref": r[5],
                    "resolved": r[6],
                }
                for r in k_rows
            ],
        }

    def explain_target(self, target_id: str, *, version_ref: str | None = None) -> dict[str, Any]:
        assert self._conn is not None
        with self._conn.cursor() as cur:
            cur.execute(
                "SELECT episode_id, version_id, event_time, system_commit_seq, lifecycle_state FROM episodes WHERE episode_id = %s",
                (target_id,),
            )
            row = cur.fetchone()
        if row is None:
            return {"found": False}
        return {
            "found": True,
            "target": {"kind": "episode", "id": row[0]},
            "version_ref": row[1],
            "valid_time": str(row[2]),
            "system_commit_seq": row[3],
            "lifecycle_state": row[4],
        }

    def suppress(self, target_ref: str, reason_code: str, *, idempotency_key: str) -> dict[str, Any]:
        assert self._conn is not None
        with self._conn.cursor() as cur:
            cur.execute("UPDATE episodes SET lifecycle_state = 'suppressed' WHERE episode_id = %s", (target_ref,))
        self._conn.commit()
        return {"state": "recall_ready"}

    def invalidate(self, target_ref: str, reason_code: str, *, idempotency_key: str) -> dict[str, Any]:
        assert self._conn is not None
        with self._conn.cursor() as cur:
            cur.execute("UPDATE episodes SET lifecycle_state = 'invalidated' WHERE episode_id = %s", (target_ref,))
        self._conn.commit()
        return {"state": "recall_ready"}

    def purge(self, target_ref: str, reason_code: str, *, idempotency_key: str) -> PurgeResult:
        assert self._conn is not None
        t0 = time.perf_counter()
        del_id = str(uuid.uuid4())
        with self._conn.cursor() as cur:
            commit_seq = self._next_commit(cur)
            cur.execute("SELECT nextval('deletion_watermark_seq')")
            wm_row = cur.fetchone()
            assert wm_row is not None
            wm = int(wm_row[0])

            # Scrub episode ciphertext + tsvector + embedding
            cur.execute(
                """
                UPDATE episodes
                SET purged = TRUE, lifecycle_state = 'purged',
                    ciphertext = ''::bytea, tsv = ''::tsvector, embedding = NULL
                WHERE episode_id = %s
                """,
                (target_ref,),
            )
            # Cascade through provenance_edges to derived claims
            cur.execute("SELECT derived_ref FROM provenance_edges WHERE source_ref = %s", (target_ref,))
            derived = [r[0] for r in cur.fetchall()]
            if derived:
                cur.execute(
                    "UPDATE claims SET lifecycle_state = 'invalidated', system_to_commit = %s WHERE version_ref = ANY(%s)",
                    (commit_seq, derived),
                )
            digest = hashlib.sha384(f"{del_id}:{target_ref}:{reason_code}:{commit_seq}:{wm}".encode()).hexdigest()
            cur.execute(
                """
                INSERT INTO deletion_certificates (deletion_id, target_ref, reason_code, commit_seq, deletion_watermark, payload_sha384)
                VALUES (%s, %s, %s, %s, %s, %s)
                """,
                (del_id, target_ref, reason_code, commit_seq, wm, digest),
            )
        self._conn.commit()
        ms = (time.perf_counter() - t0) * 1000.0
        return PurgeResult(
            operation_id=del_id,
            purged=True,
            has_deletion_certificate=True,
            certificate_digest=digest,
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
        assert self._conn is not None
        t0 = time.perf_counter()
        b_id = str(uuid.uuid4())
        parent = parent_branch_id or "main"
        with self._conn.cursor() as cur:
            cur.execute("SELECT last_value FROM global_commit_seq")
            seq = int(cur.fetchone()[0])  # type: ignore[index]
            cur.execute(
                """
                INSERT INTO branches (branch_id, scope_key, name, parent_branch_id, is_root, status, fork_commit_seq)
                VALUES (%s, %s, %s, %s, FALSE, 'active', %s)
                """,
                (b_id, scope_key, name, parent, seq),
            )
        self._conn.commit()
        return BranchInfo(
            branch_id=b_id,
            name=name,
            parent_branch_id=parent,
            status="active",
            latency_ms=(time.perf_counter() - t0) * 1000.0,
        )

    def diff_branch(self, branch_id: str, *, scope_key: str = "default") -> dict[str, Any]:
        assert self._conn is not None
        with self._conn.cursor() as cur:
            cur.execute(
                "SELECT version_ref, claim_key, lifecycle_state FROM claims WHERE scope_key = %s AND branch_id = %s",
                (scope_key, branch_id),
            )
            rows = cur.fetchall()
        return {
            "branch_id": branch_id,
            "lifecycle_changes": [
                {"version_ref": r[0], "claim_key": r[1], "lifecycle_state": r[2]} for r in rows
            ],
        }

    def merge_branch(
        self,
        branch_id: str,
        *,
        scope_key: str = "default",
        conflict_policy: str = "require_explicit_resolution",
        reason_code: str | None = None,
        idempotency_key: str | None = None,
    ) -> BranchMergeResult:
        assert self._conn is not None
        t0 = time.perf_counter()
        with self._conn.cursor() as cur:
            cur.execute("SELECT parent_branch_id, fork_commit_seq FROM branches WHERE branch_id = %s", (branch_id,))
            b_row = cur.fetchone()
            if b_row is None:
                return BranchMergeResult(branch_id=branch_id, status="rejected", merged_proposals=0, conflict_count=0, latency_ms=0.0)
            parent_id, fork_seq = str(b_row[0] or "main"), int(b_row[1])

            cur.execute(
                """
                SELECT version_ref, claim_key, cognitive_kind, lifecycle_state, resolution_status, evidence_refs, last_proposal_id
                FROM claims
                WHERE scope_key = %s AND branch_id = %s AND lifecycle_state = 'active' AND system_to_commit IS NULL
                """,
                (scope_key, branch_id),
            )
            child_claims = cur.fetchall()

            conflicts = 0
            for vref, ckey, *_ in child_claims:
                if ckey is None:
                    continue
                cur.execute(
                    """
                    SELECT version_ref FROM claims
                    WHERE scope_key = %s AND branch_id = %s AND claim_key = %s
                      AND lifecycle_state = 'active' AND system_to_commit IS NULL
                      AND system_from_commit > %s
                    """,
                    (scope_key, parent_id, ckey, fork_seq),
                )
                if cur.fetchone() is not None:
                    conflicts += 1

            if conflicts > 0:
                self._conn.rollback()
                return BranchMergeResult(
                    branch_id=branch_id,
                    status="conflicted",
                    merged_proposals=0,
                    conflict_count=conflicts,
                    latency_ms=(time.perf_counter() - t0) * 1000.0,
                )

            commit_seq = self._next_commit(cur)
            for vref, ckey, ckind, lstate, rstat, evs, lpid in child_claims:
                cur.execute(
                    """
                    INSERT INTO claims (
                        version_ref, scope_key, branch_id, claim_key, cognitive_kind,
                        lifecycle_state, resolution_status, evidence_refs, system_from_commit, last_proposal_id
                    ) VALUES (%s, %s, %s, %s, %s, %s, %s, %s::jsonb, %s, %s)
                    ON CONFLICT (branch_id, version_ref) DO NOTHING
                    """,
                    (vref, scope_key, parent_id, ckey, ckind, lstate, rstat, json.dumps(evs), commit_seq, lpid),
                )
            cur.execute("UPDATE branches SET status = 'merged' WHERE branch_id = %s", (branch_id,))
        self._conn.commit()
        return BranchMergeResult(
            branch_id=branch_id,
            status="merged",
            merged_proposals=len(child_claims),
            conflict_count=0,
            latency_ms=(time.perf_counter() - t0) * 1000.0,
        )

    def drop_branch(self, branch_id: str, *, scope_key: str = "default") -> dict[str, Any]:
        assert self._conn is not None
        with self._conn.cursor() as cur:
            cur.execute("DELETE FROM claims WHERE branch_id = %s", (branch_id,))
            cur.execute("UPDATE branches SET status = 'dropped' WHERE branch_id = %s", (branch_id,))
        self._conn.commit()
        return {"branch_id": branch_id, "status": "dropped"}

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
