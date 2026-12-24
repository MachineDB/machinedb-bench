"""Pillar 4: Objective DIY Engineering Tax audit (Postgres naive vs Postgres governed vs MachineDB)."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any


def _count_code_lines(path: Path) -> dict[str, int]:
    total = 0
    code = 0
    sql_ddl = 0
    in_docstring = False
    for line in path.read_text(encoding="utf-8").splitlines():
        total += 1
        s = line.strip()
        if not s or s.startswith("#"):
            continue
        if s.startswith('"""') or s.startswith("'''"):
            quote = s[:3]
            if s.count(quote) == 1:
                in_docstring = not in_docstring
            continue
        if in_docstring:
            continue
        code += 1
        if re.search(r"\bCREATE\s+(TABLE|INDEX|UNIQUE\s+INDEX|SEQUENCE)\b", s, re.IGNORECASE):
            sql_ddl += 1
    return {"total_lines": total, "non_blank_code_lines": code, "sql_ddl_objects": sql_ddl}


def compute_diy_tax(
    *,
    adapters_dir: Path,
    scaling_results: dict[str, dict[str, Any]],
    governance_results: dict[str, list[dict[str, Any]]],
) -> dict[str, Any]:
    """Compare code complexity, schema sprawl, latency tax, and remaining unclosed gaps."""
    naive_stats = _count_code_lines(adapters_dir / "postgres_naive.py")
    gov_stats = _count_code_lines(adapters_dir / "postgres_governed.py")
    mdb_stats = _count_code_lines(adapters_dir / "machinedb_http.py")

    pg_naive = scaling_results.get("postgres_naive", {})
    pg_gov = scaling_results.get("postgres_governed", {})

    def _ratio(a: float | None, b: float | None) -> float | None:
        if not a or not b or b == 0:
            return None
        return round(a / b, 2)

    ingest_tax = _ratio(
        (pg_gov.get("durable_ingest") or {}).get("p50_ms"),
        (pg_naive.get("durable_ingest") or {}).get("p50_ms"),
    )
    recall_tax = _ratio(
        (pg_gov.get("warm_lexical_recall") or {}).get("p50_ms"),
        (pg_naive.get("warm_lexical_recall") or {}).get("p50_ms"),
    )

    def _pass_count(name: str) -> tuple[int, int]:
        checks = governance_results.get(name, [])
        return sum(1 for c in checks if c.get("passed")), len(checks)

    mdb_pass, mdb_tot = _pass_count("machinedb")
    pg_n_pass, pg_n_tot = _pass_count("postgres_naive")
    pg_g_pass, pg_g_tot = _pass_count("postgres_governed")
    sq_pass, sq_tot = _pass_count("sqlite_fts_vec")

    return {
        "code_footprint": {
            "postgres_naive": naive_stats,
            "postgres_governed_diy": gov_stats,
            "machinedb_thin_client_adapter": mdb_stats,
            "extra_diy_code_lines_over_naive": gov_stats["non_blank_code_lines"] - naive_stats["non_blank_code_lines"],
            "extra_sql_ddl_objects": gov_stats["sql_ddl_objects"] - naive_stats["sql_ddl_objects"],
        },
        "postgres_governance_latency_tax": {
            "ingest_p50_multiplier": ingest_tax,
            "recall_p50_multiplier": recall_tax,
        },
        "governance_pass_scores": {
            "machinedb": f"{mdb_pass}/{mdb_tot}",
            "postgres_governed": f"{pg_g_pass}/{pg_g_tot}",
            "postgres_naive": f"{pg_n_pass}/{pg_n_tot}",
            "sqlite_fts_vec": f"{sq_pass}/{sq_tot}",
        },
        "invariants_still_missing_in_diy_postgres": [
            "Encrypted full-text search index (Postgres GIN tsvector leaks lowercase lexemes on disk even when row ciphertext uses AES-256-GCM)",
            "Tamper-evident cryptographic commit chain + Merkle archive seals + KMS-signed DeletionCertificateV1",
            "Crash-safe durable AES-GCM nonce reservation ledger + key-wrap (KWP) rotation across tenant KEK hierarchy",
            "True zero-TOCTOU in-process reader-lease fencing during concurrent purge (C-015) without table-wide locking",
            "Native 14-tool MCP server, 4 typed SDKs, and multi-scope isolation without custom application middleware",
        ],
    }
