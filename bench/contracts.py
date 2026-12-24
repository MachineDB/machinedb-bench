"""Backend-neutral protocol and canonical benchmark result models."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Protocol


@dataclass
class EpisodeInput:
    """One deterministic episode to ingest."""

    key: str
    scope_key: str
    content: Any
    content_type: str = "text"  # "text" | "json"
    actor: str = "user"
    event_time: str = "2026-12-01T12:00:00Z"
    classification: str = "internal"  # public | internal | confidential | restricted
    source_kind: str = "document"
    source_reference: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)
    embedding: list[float] | None = None


@dataclass
class IngestResult:
    episode_id: str
    operation_id: str
    consistency_token: str | None
    latency_ms: float
    raw: dict[str, Any] = field(default_factory=dict)


@dataclass
class RecallSegment:
    segment_id: str
    content: Any
    boundary: str = "data"
    classification: str = "internal"
    source_refs: list[dict[str, str]] = field(default_factory=list)
    event_time: str | None = None


@dataclass
class RecallResult:
    segments: list[RecallSegment]
    latency_ms: float
    raw: dict[str, Any] = field(default_factory=dict)


@dataclass
class ProposalResult:
    proposal_id: str
    status: str  # committed | quarantined | pending_approval | conflicted | rejected | unsupported
    latency_ms: float
    conflict_kind: str | None = None
    raw: dict[str, Any] = field(default_factory=dict)


@dataclass
class PurgeResult:
    operation_id: str
    purged: bool
    has_deletion_certificate: bool
    certificate_digest: str | None
    latency_ms: float
    raw: dict[str, Any] = field(default_factory=dict)


@dataclass
class BranchInfo:
    branch_id: str
    name: str
    parent_branch_id: str | None
    status: str
    latency_ms: float


@dataclass
class BranchMergeResult:
    branch_id: str
    status: str  # merged | conflicted | unsupported
    merged_proposals: int
    conflict_count: int
    latency_ms: float
    raw: dict[str, Any] = field(default_factory=dict)


@dataclass
class LatencyStats:
    samples: int
    total_ms: float
    mean_ms: float
    p50_ms: float
    p95_ms: float
    p99_ms: float
    min_ms: float
    max_ms: float
    ops_per_sec: float

    @classmethod
    def from_samples(cls, samples_ms: list[float], wall_ms: float | None = None) -> "LatencyStats":
        if not samples_ms:
            return cls(0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
        ordered = sorted(samples_ms)
        n = len(ordered)
        total = sum(ordered)
        denom_s = (wall_ms if wall_ms is not None else total) / 1000.0

        def pct(p: float) -> float:
            idx = min(n - 1, max(0, int((p / 100.0) * n + 0.999999) - 1))
            return ordered[idx]

        return cls(
            samples=n,
            total_ms=round(total, 3),
            mean_ms=round(total / n, 4),
            p50_ms=round(pct(50.0), 4),
            p95_ms=round(pct(95.0), 4),
            p99_ms=round(pct(99.0), 4),
            min_ms=round(ordered[0], 4),
            max_ms=round(ordered[-1], 4),
            ops_per_sec=round(n / denom_s, 2) if denom_s > 0 else 0.0,
        )

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class MemoryBackend(Protocol):
    """Unified interface implemented by every benchmarked backend."""

    name: str
    description: str
    supports_native_governance: bool
    data_dir: str

    def start(self) -> None: ...
    def stop(self) -> None: ...
    def restart(self) -> float:
        """Cleanly stop and reopen the backend from disk; return reopen latency in ms."""
        ...

    def rss_bytes(self) -> int: ...
    def disk_bytes(self) -> int: ...

    def ingest_episode(self, ep: EpisodeInput, *, idempotency_key: str) -> IngestResult: ...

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
    ) -> RecallResult: ...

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
    ) -> ProposalResult: ...

    def inspect_claims(
        self,
        *,
        scope_key: str = "default",
        branch_id: str | None = None,
    ) -> dict[str, Any]: ...

    def explain_target(self, target_id: str, *, version_ref: str | None = None) -> dict[str, Any]: ...

    def suppress(self, target_ref: str, reason_code: str, *, idempotency_key: str) -> dict[str, Any]: ...
    def invalidate(self, target_ref: str, reason_code: str, *, idempotency_key: str) -> dict[str, Any]: ...
    def purge(self, target_ref: str, reason_code: str, *, idempotency_key: str) -> PurgeResult: ...

    def fork_branch(
        self,
        *,
        name: str,
        scope_key: str = "default",
        parent_branch_id: str | None = None,
        idempotency_key: str | None = None,
    ) -> BranchInfo: ...

    def diff_branch(self, branch_id: str, *, scope_key: str = "default") -> dict[str, Any]: ...

    def merge_branch(
        self,
        branch_id: str,
        *,
        scope_key: str = "default",
        conflict_policy: str = "require_explicit_resolution",
        reason_code: str | None = None,
        idempotency_key: str | None = None,
    ) -> BranchMergeResult: ...

    def drop_branch(self, branch_id: str, *, scope_key: str = "default") -> dict[str, Any]: ...

    def snapshot_backup(self, backup_path: str) -> float: ...
    def restore_backup(self, backup_path: str) -> float: ...
