"""Properly-indexed SQLite 3.55 + FTS5 (BM25) + sqlite-vec embedded baseline (non-strawman!)."""

from __future__ import annotations

import json
import os
import shutil
import sqlite3
import struct
import tempfile
import time
import uuid
from typing import Any

import sqlite_vec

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
from ..runners.processes import dir_size_bytes, process_tree_rss_bytes


def _pack_f32(vec: list[float]) -> bytes:
    return struct.pack(f"<{len(vec)}f", *vec)


class SqliteFtsVecAdapter:
    """Embedded SQLite (WAL + synchronous=FULL) with real FTS5 BM25 + sqlite-vec indexes."""

    name = "sqlite_fts_vec"
    description = "SQLite 3.55 (WAL, synchronous=FULL) + FTS5 BM25 + sqlite-vec (embedded, unencrypted, no governance)"
    supports_native_governance = False

    def __init__(self, *, embedding_dim: int = 128, strict_fullfsync: bool = True) -> None:
        tmp_root = os.environ.get("MACHINEDB_BENCH_TMPDIR") or None
        self.data_dir = tempfile.mkdtemp(prefix="mdb-bench-sqlite-", dir=tmp_root)
        self._db_path = os.path.join(self.data_dir, "memory.db")
        self._dim = embedding_dim
        self._strict_fullfsync = strict_fullfsync
        self._conn: sqlite3.Connection | None = None

    def _open_conn(self) -> float:
        t0 = time.perf_counter()
        conn = sqlite3.connect(self._db_path)
        conn.enable_load_extension(True)
        sqlite_vec.load(conn)
        conn.enable_load_extension(False)
        conn.execute("PRAGMA journal_mode = WAL")
        conn.execute("PRAGMA synchronous = FULL")
        conn.execute(f"PRAGMA fullfsync = {'ON' if self._strict_fullfsync else 'OFF'}")
        conn.execute("PRAGMA temp_store = MEMORY")
        conn.execute("PRAGMA mmap_size = 268435456")
        self._conn = conn
        return (time.perf_counter() - t0) * 1000.0

    def start(self) -> None:
        self._open_conn()
        assert self._conn is not None
        self._conn.executescript(
            f"""
            CREATE TABLE IF NOT EXISTS episodes (
                rowid INTEGER PRIMARY KEY AUTOINCREMENT,
                episode_id TEXT UNIQUE NOT NULL,
                idempotency_key TEXT UNIQUE,
                scope_key TEXT NOT NULL,
                actor TEXT NOT NULL,
                content_type TEXT NOT NULL,
                content TEXT NOT NULL,
                event_time TEXT NOT NULL,
                classification TEXT NOT NULL,
                source_kind TEXT NOT NULL,
                metadata_json TEXT NOT NULL DEFAULT '{{}}'
            );
            CREATE INDEX IF NOT EXISTS idx_sq_ep_scope ON episodes (scope_key);

            CREATE VIRTUAL TABLE IF NOT EXISTS episodes_fts USING fts5(
                content,
                scope_key UNINDEXED,
                content='episodes',
                content_rowid='rowid',
                tokenize='porter unicode61'
            );

            CREATE TRIGGER IF NOT EXISTS episodes_ai AFTER INSERT ON episodes BEGIN
                INSERT INTO episodes_fts(rowid, content, scope_key) VALUES (new.rowid, new.content, new.scope_key);
            END;
            CREATE TRIGGER IF NOT EXISTS episodes_ad AFTER DELETE ON episodes BEGIN
                INSERT INTO episodes_fts(episodes_fts, rowid, content, scope_key) VALUES('delete', old.rowid, old.content, old.scope_key);
            END;

            CREATE VIRTUAL TABLE IF NOT EXISTS episodes_vec USING vec0(
                episode_rowid INTEGER PRIMARY KEY,
                embedding float[{self._dim}] distance_metric=cosine
            );

            CREATE TABLE IF NOT EXISTS claims (
                claim_key TEXT PRIMARY KEY,
                scope_key TEXT NOT NULL,
                target_ref TEXT NOT NULL,
                cognitive_kind TEXT NOT NULL,
                evidence_refs_json TEXT NOT NULL DEFAULT '[]'
            );
            """
        )
        self._conn.commit()

    def stop(self) -> None:
        if self._conn is not None:
            self._conn.close()
            self._conn = None
        if os.path.exists(self.data_dir):
            shutil.rmtree(self.data_dir, ignore_errors=True)

    def restart(self) -> float:
        if self._conn is not None:
            self._conn.close()
            self._conn = None
        return self._open_conn()

    def rss_bytes(self) -> int:
        # In-process library: report SQLite database page allocation instead of conflating with Python runner RSS
        if self._conn is None:
            return 0
        pc = self._conn.execute("PRAGMA page_count").fetchone()
        ps = self._conn.execute("PRAGMA page_size").fetchone()
        if pc and ps:
            return int(pc[0]) * int(ps[0])
        return 0

    def disk_bytes(self) -> int:
        return dir_size_bytes(self.data_dir)

    def ingest_episode(self, ep: EpisodeInput, *, idempotency_key: str) -> IngestResult:
        assert self._conn is not None
        t0 = time.perf_counter()
        ep_id = str(uuid.uuid4())
        text_content = ep.content if isinstance(ep.content, str) else json.dumps(ep.content)
        cur = self._conn.cursor()
        cur.execute(
            """
            INSERT OR IGNORE INTO episodes (
                episode_id, idempotency_key, scope_key, actor, content_type,
                content, event_time, classification, source_kind, metadata_json
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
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
            ),
        )
        row = cur.execute("SELECT rowid, episode_id FROM episodes WHERE idempotency_key = ?", (idempotency_key,)).fetchone()
        assert row is not None
        rowid, actual_id = int(row[0]), str(row[1])
        if ep.embedding is not None:
            cur.execute(
                "INSERT OR REPLACE INTO episodes_vec(episode_rowid, embedding) VALUES (?, ?)",
                (rowid, _pack_f32(ep.embedding)),
            )
        self._conn.commit()
        ms = (time.perf_counter() - t0) * 1000.0
        return IngestResult(episode_id=actual_id, operation_id=actual_id, consistency_token=actual_id, latency_ms=ms)

    def ingest_episodes_batch(
        self,
        items: list[tuple[EpisodeInput, str]],
    ) -> list[IngestResult]:
        assert self._conn is not None
        if not items:
            return []
        t0 = time.perf_counter()
        cur = self._conn.cursor()
        ids: list[str] = []
        for ep, idempotency_key in items:
            ep_id = str(uuid.uuid4())
            text_content = ep.content if isinstance(ep.content, str) else json.dumps(ep.content)
            cur.execute(
                """
                INSERT OR IGNORE INTO episodes (
                    episode_id, idempotency_key, scope_key, actor, content_type,
                    content, event_time, classification, source_kind, metadata_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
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
                ),
            )
            row = cur.execute(
                "SELECT rowid, episode_id FROM episodes WHERE idempotency_key = ?",
                (idempotency_key,),
            ).fetchone()
            assert row is not None
            rowid, actual_id = int(row[0]), str(row[1])
            if ep.embedding is not None:
                cur.execute(
                    "INSERT OR REPLACE INTO episodes_vec(episode_rowid, embedding) VALUES (?, ?)",
                    (rowid, _pack_f32(ep.embedding)),
                )
            ids.append(actual_id)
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
        placeholders = ",".join("?" for _ in scope_keys)
        cur = self._conn.cursor()
        if query_embedding is not None:
            rows = cur.execute(
                f"""
                SELECT e.episode_id, e.content, e.content_type, e.classification
                FROM episodes_vec v
                JOIN episodes e ON e.rowid = v.episode_rowid
                WHERE v.embedding MATCH ? AND k = ? AND e.scope_key IN ({placeholders})
                ORDER BY v.distance
                """,
                (_pack_f32(query_embedding), max_segments, *scope_keys),
            ).fetchall()
        else:
            # Sanitize query tokens for FTS5 MATCH
            tokens = [tok.strip('"*():^') for tok in query.split() if tok.strip('"*():^')]
            fts_query = " OR ".join(f'"{t}"' for t in tokens) if tokens else '""'
            rows = cur.execute(
                f"""
                SELECT e.episode_id, e.content, e.content_type, e.classification
                FROM episodes_fts f
                JOIN episodes e ON e.rowid = f.rowid
                WHERE episodes_fts MATCH ? AND e.scope_key IN ({placeholders})
                ORDER BY bm25(episodes_fts)
                LIMIT ?
                """,
                (fts_query, *scope_keys, max_segments),
            ).fetchall()
        ms = (time.perf_counter() - t0) * 1000.0
        segs = [
            RecallSegment(
                segment_id=r[0],
                content=json.loads(r[1]) if r[2] == "json" else r[1],
                boundary="data",
                classification=r[3],
                source_refs=[{"source_id": r[0], "source_version": "unversioned"}],
            )
            for r in rows
        ]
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
        key = claim_key or target_ref
        if kind in ("assert", "supersede", "promote_instruction"):
            self._conn.execute(
                """
                INSERT OR REPLACE INTO claims (claim_key, scope_key, target_ref, cognitive_kind, evidence_refs_json)
                VALUES (?, ?, ?, ?, ?)
                """,
                (key, scope_key, target_ref, cognitive_kind, json.dumps(evidence_refs or [])),
            )
        elif kind in ("retract", "invalidate", "suppress"):
            self._conn.execute("DELETE FROM claims WHERE claim_key = ? OR target_ref = ?", (key, target_ref))
        self._conn.commit()
        return ProposalResult(proposal_id=pid, status="committed", latency_ms=(time.perf_counter() - t0) * 1000.0)

    def inspect_claims(self, *, scope_key: str = "default", branch_id: str | None = None) -> dict[str, Any]:
        assert self._conn is not None
        rows = self._conn.execute(
            "SELECT claim_key, target_ref, cognitive_kind, evidence_refs_json FROM claims WHERE scope_key = ?",
            (scope_key,),
        ).fetchall()
        return {
            "scope_key": scope_key,
            "branch_id": "main",
            "claims": [
                {
                    "claim_key": r[0],
                    "version_ref": r[1],
                    "cognitive_kind": r[2],
                    "lifecycle_state": "active",
                    "resolution_status": "accepted",
                    "evidence_refs": json.loads(r[3]),
                }
                for r in rows
            ],
            "conflicts": [],
        }

    def explain_target(self, target_id: str, *, version_ref: str | None = None) -> dict[str, Any]:
        return {"supported": False}

    def suppress(self, target_ref: str, reason_code: str, *, idempotency_key: str) -> dict[str, Any]:
        assert self._conn is not None
        self._conn.execute("DELETE FROM episodes WHERE episode_id = ?", (target_ref,))
        self._conn.commit()
        return {"state": "deleted_in_place"}

    def invalidate(self, target_ref: str, reason_code: str, *, idempotency_key: str) -> dict[str, Any]:
        return self.suppress(target_ref, reason_code, idempotency_key=idempotency_key)

    def purge(self, target_ref: str, reason_code: str, *, idempotency_key: str) -> PurgeResult:
        assert self._conn is not None
        t0 = time.perf_counter()
        row = self._conn.execute("SELECT rowid FROM episodes WHERE episode_id = ?", (target_ref,)).fetchone()
        if row is not None:
            self._conn.execute("DELETE FROM episodes_vec WHERE episode_rowid = ?", (row[0],))
            self._conn.execute("DELETE FROM episodes WHERE rowid = ?", (row[0],))
        self._conn.commit()
        return PurgeResult(
            operation_id=str(uuid.uuid4()),
            purged=True,
            has_deletion_certificate=False,
            certificate_digest=None,
            latency_ms=(time.perf_counter() - t0) * 1000.0,
        )

    def fork_branch(self, *, name: str, scope_key: str = "default", parent_branch_id: str | None = None, idempotency_key: str | None = None) -> BranchInfo:
        return BranchInfo(branch_id="main", name="main", parent_branch_id=None, status="unsupported", latency_ms=0.0)

    def diff_branch(self, branch_id: str, *, scope_key: str = "default") -> dict[str, Any]:
        return {"supported": False}

    def merge_branch(self, branch_id: str, *, scope_key: str = "default", conflict_policy: str = "require_explicit_resolution", reason_code: str | None = None, idempotency_key: str | None = None) -> BranchMergeResult:
        return BranchMergeResult(branch_id=branch_id, status="unsupported", merged_proposals=0, conflict_count=0, latency_ms=0.0)

    def drop_branch(self, branch_id: str, *, scope_key: str = "default") -> dict[str, Any]:
        return {"supported": False}

    def snapshot_backup(self, backup_path: str) -> float:
        t0 = time.perf_counter()
        if self._conn is not None:
            self._conn.execute("PRAGMA wal_checkpoint(TRUNCATE)")
            self._conn.close()
            self._conn = None
        if os.path.exists(backup_path):
            shutil.rmtree(backup_path)
        shutil.copytree(self.data_dir, backup_path)
        self._open_conn()
        return (time.perf_counter() - t0) * 1000.0

    def restore_backup(self, backup_path: str) -> float:
        t0 = time.perf_counter()
        if self._conn is not None:
            self._conn.close()
            self._conn = None
        shutil.rmtree(self.data_dir)
        shutil.copytree(backup_path, self.data_dir)
        self._open_conn()
        return (time.perf_counter() - t0) * 1000.0
