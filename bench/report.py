"""Generate JSON, Markdown, and self-contained interactive HTML visual benchmark reports."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any


def write_markdown_report(report: dict[str, Any], out_path: Path) -> None:
    meta = report["meta"]
    gov = report["pillar1_governance"]
    scale = report["pillar2_scaling"]
    vec = report["pillar2_vector_crossover"]
    diy = report["pillar4_diy_tax"]

    backends = list(scale.keys())
    lines: list[str] = [
        "# MachineDB Phase 1 Comparative Benchmark Report",
        "",
        f"- **Timestamp (UTC):** `{meta['timestamp_utc']}`",
        f"- **Host:** `{meta['cpu']}` ({meta['cpu_cores']} cores, {meta['ram_gib']} GiB RAM, `{meta['os']}`)",
        f"- **MachineDB Commit:** `{meta['machinedb_commit']}` (`machinedb-agent`: `{meta['machinedb_agent_commit']}`)",
        f"- **Seed:** `{hex(meta['seed'])}` · **Scale:** `{meta['records']}` records × `{meta['payload_bytes']}B`, `{meta['queries']}` queries",
        "- **Durability Parity:** Equal macOS `F_FULLFSYNC` power-loss durability across all engines (`machinedb` `SyncAll`, `postgres` `wal_sync_method=fsync_writethrough` + `ANALYZE`, `sqlite` `PRAGMA fullfsync=ON`).",
        "- **Transport Boundary Note:** `machinedb` runs over HTTP/JSON + Bearer auth (`machinedb-agent`); `postgres_*` runs over local TCP (`psycopg`); `sqlite_fts_vec` runs in-process.",
        "",
        "---",
        "",
        "## Pillar 1: Governance & Failure-Mode Gauntlet",
        "",
        "| Check | " + " | ".join(backends) + " |",
        "|---|" + "|".join(["---"] * len(backends)) + "|",
    ]

    check_ids = [c["check_id"] for c in gov[backends[0]]]
    for idx, cid in enumerate(check_ids):
        title = gov[backends[0]][idx]["title"]
        row_cells = []
        for b in backends:
            c = gov[b][idx]
            badge = "PASS" if c["passed"] else "FAIL"
            row_cells.append(f"**{badge}**")
        lines.append(f"| {title} (`{cid}`) | " + " | ".join(row_cells) + " |")

    lines.append("")
    lines.append("### Notable Governance Details")
    for b in backends:
        lines.append(f"- **{b}** ({diy['governance_pass_scores'][b]}):")
        for c in gov[b]:
            lines.append(f"  - `{c['check_id']}` ({c['score']}): {c['summary']}")

    lines += [
        "",
        "---",
        "",
        "## Pillar 2: Systems Performance & Resource Footprint (1,000 Records, 512B)",
        "",
        "| Metric | " + " | ".join(backends) + " |",
        "|---|" + "|".join(["---:"] * len(backends)) + "|",
    ]

    def _row(label: str, fn) -> str:
        return f"| {label} | " + " | ".join(str(fn(scale[b])) for b in backends) + " |"

    lines += [
        _row("Durable Ingest P50 (ms)", lambda s: s["durable_ingest"]["p50_ms"]),
        _row("Durable Ingest P95 (ms)", lambda s: s["durable_ingest"]["p95_ms"]),
        _row("Durable Ingest Throughput (writes/s)", lambda s: s["durable_ingest"]["ops_per_sec"]),
        _row("First Read-After-Write Recall (ms)", lambda s: s["read_after_write_first_recall_ms"]),
        _row("Warm Lexical Recall P50 (ms)", lambda s: s["warm_lexical_recall"]["p50_ms"]),
        _row("Warm Lexical Recall P95 (ms)", lambda s: s["warm_lexical_recall"]["p95_ms"]),
        _row("Warm Lexical Recall P99 (ms)", lambda s: s["warm_lexical_recall"]["p99_ms"]),
        _row("Warm Lexical QPS (1 thread)", lambda s: s["warm_lexical_recall"]["ops_per_sec"]),
        _row("Lexical Top-1 Accuracy", lambda s: f"{s['lexical_top1_accuracy']} ({s['lexical_top1_pct']}%)"),
        _row("Concurrent Recall QPS (8 workers)", lambda s: s["concurrent_lexical_recall"]["ops_per_sec"]),
        _row("Concurrent Recall P95 (ms)", lambda s: s["concurrent_lexical_recall"]["p95_ms"]),
        _row("Clean Reopen Time (ms)", lambda s: s["reopen_ms"]),
        _row("Post-Reopen Recall P95 (ms)", lambda s: s["post_reopen_recall"]["p95_ms"]),
        _row("Resident Memory RSS (MiB)", lambda s: s["rss_mib"]),
        _row("On-Disk Footprint (Allocated MiB)", lambda s: s["disk_mib"]),
        _row("Disk Amplification (× raw payload)", lambda s: f"{s['disk_amplification']}×"),
        _row("Claim Assert P50 (ms)", lambda s: (s.get("governance_ops", {}).get("claim_assert") or {}).get("p50_ms", "n/a")),
        _row("Claim Supersede P50 (ms)", lambda s: (s.get("governance_ops", {}).get("claim_supersede") or {}).get("p50_ms", "n/a")),
        _row("Branch Fork+Claim+Diff+Merge P50 (ms)", lambda s: (s.get("governance_ops", {}).get("branch_fork_claim_diff_merge") or {}).get("p50_ms", "n/a")),
        "",
        "### Vector Search Scaling Crossover (MachineDB Exact & HNSW vs. pgvector HNSW vs. sqlite-vec)",
        "",
        "| Vectors | Dim | MachineDB Exact (ms) | MachineDB HNSW Mean / P95 (R@10) | pgvector HNSW Mean / P95 (R@10) | sqlite-vec (ms) | MDB HNSW vs. pgvector |",
        "|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in vec:
        lines.append(
            f"| {r['vectors']:,} | {r['dim']} | {r['machinedb_exact_mean_ms']} | "
            f"**{r.get('machinedb_hnsw_mean_ms', 'n/a')} / {r.get('machinedb_hnsw_p95_ms', 'n/a')}** ({r.get('machinedb_hnsw_recall10_pct', 'n/a')}%) | "
            f"{r['pgvector_hnsw_mean_ms']} / {r['pgvector_hnsw_p95_ms']} ({r['pgvector_hnsw_recall10_pct']}%) | "
            f"{r['sqlite_vec_mean_ms']} | **{r.get('mdb_hnsw_vs_pgvector', 'n/a')}×** |"
        )

    lines += [
        "",
        "---",
        "",
        "## Pillar 4: DIY Engineering Tax (PostgreSQL + pgvector vs. MachineDB)",
        "",
        f"- **Governance Pass Scores:** `machinedb` **{diy['governance_pass_scores']['machinedb']}** · "
        f"`postgres_governed` **{diy['governance_pass_scores']['postgres_governed']}** · "
        f"`postgres_naive` **{diy['governance_pass_scores']['postgres_naive']}** · "
        f"`sqlite_fts_vec` **{diy['governance_pass_scores']['sqlite_fts_vec']}**",
        f"- **Extra DIY code over naive Postgres:** `+{diy['code_footprint']['extra_diy_code_lines_over_naive']}` code lines, "
        f"`+{diy['code_footprint']['extra_sql_ddl_objects']}` DDL objects",
        f"- **Postgres governance latency tax (governed vs. naive):** "
        f"Ingest P50 `{diy['postgres_governance_latency_tax']['ingest_p50_multiplier']}×`, "
        f"Recall P50 `{diy['postgres_governance_latency_tax']['recall_p50_multiplier']}×`",
        "",
        "### Remaining Gaps Even in DIY Governed Postgres",
    ]
    for gap in diy["invariants_still_missing_in_diy_postgres"]:
        lines.append(f"- {gap}")

    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def build_interactive_html(report: dict[str, Any]) -> str:
    """Build a self-contained HTML dashboard with SVG charts for direct rendering."""
    scale = report["pillar2_scaling"]
    gov = report["pillar1_governance"]
    vec = report["pillar2_vector_crossover"]
    diy = report["pillar4_diy_tax"]
    meta = report["meta"]

    backends = list(scale.keys())
    labels = {
        "machinedb": "MachineDB",
        "postgres_governed": "PG 18 (DIY Gov)",
        "postgres_naive": "PG 18 (Naive)",
        "sqlite_fts_vec": "SQLite FTS5",
    }
    colors = {
        "machinedb": "#2563eb",
        "postgres_governed": "#7c3aed",
        "postgres_naive": "#059669",
        "sqlite_fts_vec": "#d97706",
    }

    def hbar_svg(title: str, unit: str, values: list[tuple[str, float, str]], *, lower_is_better: bool = True) -> str:
        vmax = max((v for _, v, _ in values), default=1.0) or 1.0
        row_h = 34
        pad_top = 34
        h = pad_top + len(values) * row_h + 14
        w = 460
        label_w = 130
        bar_max_w = 235
        rows_svg = []
        for idx, (lbl, val, col) in enumerate(values):
            y = pad_top + idx * row_h
            bw = max(3.0, (val / vmax) * bar_max_w)
            rows_svg.append(
                f'<text x="{label_w - 8}" y="{y + 16}" text-anchor="end" font-size="12" fill="#334155" font-weight="600">{lbl}</text>'
                f'<rect x="{label_w}" y="{y + 3}" width="{bw:.1f}" height="20" rx="4" fill="{col}" opacity="0.9"/>'
                f'<text x="{label_w + bw + 8:.1f}" y="{y + 17}" font-size="12" fill="#0f172a" font-weight="600">{val:g} {unit}</text>'
            )
        hint = "lower is better" if lower_is_better else "higher is better"
        return (
            f'<svg viewBox="0 0 {w} {h}" width="100%" style="max-width:{w}px;background:#fff;border:1px solid #e2e8f0;border-radius:10px">'
            f'<text x="14" y="21" font-size="13" font-weight="700" fill="#0f172a">{title}</text>'
            f'<text x="{w - 14}" y="21" text-anchor="end" font-size="11" fill="#64748b">{hint}</text>'
            + "".join(rows_svg)
            + "</svg>"
        )

    ingest_chart = hbar_svg(
        "Durable Write Latency (P50)",
        "ms",
        [(labels[b], scale[b]["durable_ingest"]["p50_ms"], colors[b]) for b in backends],
        lower_is_better=True,
    )
    recall_chart = hbar_svg(
        "Warm Lexical Recall Latency (P95)",
        "ms",
        [(labels[b], scale[b]["warm_lexical_recall"]["p95_ms"], colors[b]) for b in backends],
        lower_is_better=True,
    )
    qps_chart = hbar_svg(
        "Concurrent Recall Throughput (8 workers)",
        "QPS",
        [(labels[b], scale[b]["concurrent_lexical_recall"]["ops_per_sec"], colors[b]) for b in backends],
        lower_is_better=False,
    )
    gov_scores = [
        (
            labels[b],
            float(sum(1 for c in gov[b] if c["passed"])),
            colors[b],
        )
        for b in backends
    ]
    gov_chart = hbar_svg(
        f"Governance Gauntlet Score (out of {len(gov[backends[0]])})",
        f"/ {len(gov[backends[0]])}",
        gov_scores,
        lower_is_better=False,
    )

    # Vector crossover grouped bars
    vec_rows = []
    for r in vec:
        vec_rows.append(
            f"<tr>"
            f"<td><b>{r['vectors']:,} × {r['dim']}d</b></td>"
            f"<td style='color:#2563eb;font-weight:700'>{r['machinedb_exact_mean_ms']} ms <span class='muted'>(100%)</span></td>"
            f"<td style='color:#059669;font-weight:700'>{r['pgvector_hnsw_mean_ms']} ms <span class='muted'>({r['pgvector_hnsw_recall10_pct']}%)</span></td>"
            f"<td style='color:#d97706;font-weight:700'>{r['sqlite_vec_mean_ms']} ms <span class='muted'>(100%)</span></td>"
            f"<td><b>{r['hnsw_speedup_vs_mdb_exact']}×</b></td>"
            f"</tr>"
        )

    # Governance matrix table
    check_ids = [c["check_id"] for c in gov[backends[0]]]
    matrix_rows = []
    for idx, _ in enumerate(check_ids):
        title = gov[backends[0]][idx]["title"]
        tds = []
        for b in backends:
            c = gov[b][idx]
            cls = "pass" if c["passed"] else "fail"
            txt = "PASS" if c["passed"] else "FAIL"
            tds.append(f"<td><span class='pill {cls}'>{txt}</span></td>")
        matrix_rows.append(f"<tr><td><b>{title}</b></td>{''.join(tds)}</tr>")

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8"/>
<title>MachineDB Phase 1 Benchmark Results</title>
<style>
  body {{ font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif; margin: 0; padding: 20px; background: #f8fafc; color: #0f172a; }}
  .wrap {{ max-width: 1020px; margin: 0 auto; }}
  h1 {{ font-size: 22px; margin: 0 0 6px 0; }}
  h2 {{ font-size: 16px; margin: 22px 0 10px 0; color: #1e293b; }}
  .meta {{ font-size: 12px; color: #475569; margin-bottom: 18px; }}
  .grid {{ display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 14px; }}
  table {{ width: 100%; border-collapse: collapse; background: #fff; border: 1px solid #e2e8f0; border-radius: 10px; overflow: hidden; font-size: 13px; }}
  th, td {{ padding: 9px 12px; border-bottom: 1px solid #f1f5f9; text-align: left; }}
  th {{ background: #f1f5f9; font-weight: 700; color: #334155; }}
  .pill {{ display: inline-block; padding: 2px 9px; border-radius: 999px; font-size: 11px; font-weight: 700; }}
  .pass {{ background: #dcfce7; color: #166534; }}
  .fail {{ background: #fee2e2; color: #991b1b; }}
  .muted {{ color: #64748b; font-weight: 400; font-size: 11px; }}
  .callout {{ background: #eff6ff; border: 1px solid #bfdbfe; border-radius: 10px; padding: 12px 14px; margin-top: 16px; font-size: 13px; line-height: 1.5; }}
</style>
</head>
<body>
<div class="wrap">
  <h1>MachineDB Phase 1 Comparative Benchmark</h1>
  <div class="meta">
    Host: <b>{meta['cpu']}</b> ({meta['cpu_cores']} cores, {meta['ram_gib']} GiB) ·
    Corpus: <b>{meta['records']:,} records × {meta['payload_bytes']}B</b> ·
    Queries: <b>{meta['queries']}</b> ·
    MachineDB: <code>{meta['machinedb_commit'][:10]}</code> / Agent: <code>{meta['machinedb_agent_commit'][:10]}</code>
  </div>

  <div class="grid">
    {gov_chart}
    {recall_chart}
    {ingest_chart}
    {qps_chart}
  </div>

  <h2>Pillar 1 — Governance &amp; Failure-Mode Gauntlet</h2>
  <table>
    <thead>
      <tr>
        <th>Capability / Invariant</th>
        {''.join(f'<th>{labels[b]}</th>' for b in backends)}
      </tr>
    </thead>
    <tbody>
      {''.join(matrix_rows)}
    </tbody>
  </table>

  <h2>Pillar 2 — Vector Search Scaling Crossover (Exact k-NN vs. pgvector HNSW vs. sqlite-vec)</h2>
  <table>
    <thead>
      <tr>
        <th>Corpus</th>
        <th>MachineDB Exact (Recall@10)</th>
        <th>PG 18 pgvector HNSW (Recall@10)</th>
        <th>SQLite sqlite-vec (Recall@10)</th>
        <th>HNSW vs. MDB Exact</th>
      </tr>
    </thead>
    <tbody>
      {''.join(vec_rows)}
    </tbody>
  </table>

  <div class="callout">
    <b>DIY Tax Summary:</b> Emulating MachineDB's invariants on Postgres added
    <b>+{diy['code_footprint']['extra_diy_code_lines_over_naive']} code lines</b> &amp;
    <b>+{diy['code_footprint']['extra_sql_ddl_objects']} DDL objects</b>, increased Postgres recall latency by
    <b>{diy['postgres_governance_latency_tax']['recall_p50_multiplier']}×</b>, and <b>still leaked plaintext lexemes</b> in the GIN <code>tsvector</code> index on disk.
  </div>
</div>
</body>
</html>
"""


def write_all_reports(report: dict[str, Any], out_dir: Path) -> dict[str, str]:
    out_dir.mkdir(parents=True, exist_ok=True)
    json_path = out_dir / "phase1-results.json"
    md_path = out_dir / "phase1-report.md"
    html_path = out_dir / "phase1-dashboard.html"

    json_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    write_markdown_report(report, md_path)
    html_path.write_text(build_interactive_html(report), encoding="utf-8")

    return {
        "json": str(json_path),
        "markdown": str(md_path),
        "html": str(html_path),
    }
