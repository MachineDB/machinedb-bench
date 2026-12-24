"""Deterministic synthetic corpus, query, and embedding generators."""

from __future__ import annotations

import hashlib
import random
from dataclasses import dataclass

import numpy as np

from .contracts import EpisodeInput

DEFAULT_SEED = 0x6D32_7265_6361_6C6C  # matches MachineDB M2 seed

DOMAINS = [
    "auth",
    "billing",
    "payments",
    "telemetry",
    "search",
    "storage",
    "kms",
    "backup",
    "scheduler",
    "network",
    "gateway",
    "compliance",
]

SERVICES = [
    "session-store",
    "invoice-ledger",
    "webhook-relay",
    "trace-collector",
    "index-worker",
    "block-engine",
    "key-broker",
    "archive-runner",
    "cron-dispatcher",
    "ingress-bridge",
    "edge-router",
    "audit-sink",
]

DECISIONS = [
    "migrated from redis to postgresql primary cluster",
    "enabled tls 1.3 mutual authentication across east region",
    "rotated customer key wrapping envelope under dual control",
    "enforced strict read-after-write consistency watermark",
    "switched compaction target from leveled to tiered retention",
    "quarantined untrusted webhook instructions pending approval",
    "bounded prompt release to 2048 utf8 units per recall",
    "isolated speculative agent plans on copy-on-write branches",
]


@dataclass
class CorpusItem:
    index: int
    episode: EpisodeInput
    needle_token: str
    query: str


def make_corpus(
    count: int,
    *,
    seed: int = DEFAULT_SEED,
    payload_bytes: int = 512,
    scope_key: str = "default",
    embedding_dim: int = 128,
    include_embeddings: bool = False,
) -> list[CorpusItem]:
    """Generate a deterministic corpus where every record has a unique needle token + realistic domain prose."""
    rng = random.Random(seed)
    np_rng = np.random.default_rng(seed & 0xFFFF_FFFF)
    items: list[CorpusItem] = []

    for i in range(count):
        domain = DOMAINS[i % len(DOMAINS)]
        service = SERVICES[(i * 7) % len(SERVICES)]
        decision = DECISIONS[(i * 3) % len(DECISIONS)]
        digest = hashlib.sha256(f"{seed}:{i}".encode()).hexdigest()[:10]
        needle = f"adr{i:05d}{digest}"
        project_code = f"proj-{domain}-{i % 25:02d}"

        base_text = (
            f"Runbook {needle} for {project_code} ({domain} {service}): "
            f"Architecture decision {decision}. "
            f"Owner team={domain}-sre revision={i % 9 + 1} shard={i % 4}. "
        )
        if len(base_text) < payload_bytes:
            filler_words = [
                f"signal{rng.randint(100, 999)}",
                f"region{rng.choice(['iad', 'sjc', 'fra', 'nrt'])}",
                f"metric{rng.randint(10, 99)}",
            ]
            pad_chunk = " ".join(filler_words) + " "
            repeats = max(1, (payload_bytes - len(base_text)) // len(pad_chunk) + 1)
            base_text = (base_text + (pad_chunk * repeats))[:payload_bytes]

        emb: list[float] | None = None
        if include_embeddings:
            v = np_rng.standard_normal(embedding_dim, dtype=np.float32)
            norm = float(np.linalg.norm(v))
            if norm > 0:
                v = v / norm
            emb = v.tolist()

        ep = EpisodeInput(
            key=f"ep-{i:06d}",
            scope_key=scope_key,
            content=base_text,
            content_type="text",
            actor="user",
            event_time=f"2026-12-{(i % 28) + 1:02d}T{(i % 24):02d}:{(i % 60):02d}:00Z",
            classification="internal",
            source_kind="runbook",
            source_reference=f"doc://{project_code}/{needle}",
            metadata={"domain": domain, "service": service, "project": project_code},
            embedding=emb,
        )
        query = f"{needle} {domain} {service}"
        items.append(CorpusItem(index=i, episode=ep, needle_token=needle, query=query))

    return items


def sample_queries(corpus: list[CorpusItem], count: int, *, seed: int = DEFAULT_SEED) -> list[CorpusItem]:
    rng = random.Random(seed ^ 0x5A5A_5A5A)
    if count >= len(corpus):
        chosen = list(corpus)
        rng.shuffle(chosen)
        return chosen[:count]
    indices = rng.sample(range(len(corpus)), count)
    return [corpus[i] for i in indices]
