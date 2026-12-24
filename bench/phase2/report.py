"""Phase 2 Markdown report and interactive HTML dashboard generator."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any


def _cogs_per_1k_turns(meter: dict[str, Any], turns: int) -> dict[str, float]:
    scale = (1000.0 / turns) if turns > 0 else 0.0
    w_llm = meter.get("write_llm", {}).get("cost_usd", 0.0) * scale
    w_emb = meter.get("write_embed", {}).get("cost_usd", 0.0) * scale
    r_llm = meter.get("read_llm", {}).get("cost_usd", 0.0) * scale
    r_emb = meter.get("read_embed", {}).get("cost_usd", 0.0) * scale
    ans = meter.get("answer_llm", {}).get("cost_usd", 0.0) * scale
    total = w_llm + w_emb + r_llm + r_emb + ans
    return {
        "write_llm_usd": round(w_llm, 4),
        "write_embed_usd": round(w_emb, 4),
        "read_usd": round(r_llm + r_emb, 4),
        "answer_usd": round(ans, 4),
        "total_usd": round(total, 4),
    }


def generate_phase2_markdown(results: dict[str, Any]) -> str:
    meta = results["meta"]
    order = results["system_order"]
    ent = results.get("track_2a_enterprise", {})
    lme = results.get("track_2b_longmemeval", {})
    metering_2a = results.get("metering_2a", {})
    metering_2b = results.get("metering_2b", {})

    lines: list[str] = [
        "# MachineDB Phase 2 Benchmark Report — AI Memory Wrappers, Enterprise Governance, LongMemEval & LLM COGS",
        "",
        f"- **Timestamp:** `{meta['timestamp']}`",
        f"- **Models:** LLM `{meta['llm_model']}` (`temperature=0.0`), Embeddings `{meta['embed_model']}` (`1536d`) via OpenRouter (wire-metered local proxy)",
        f"- **Track 2A (Enterprise Governance):** `{meta['enterprise_scenarios']}` multi-turn scenarios (Policy Supersession, GDPR Purge, Prompt Injection, Speculative Branch Isolation)",
        f"- **Track 2B (Public LongMemEval):** `{meta['longmemeval_questions']}` stratified questions (`{meta['per_category']}` × 4 splits + `{meta['distractors_per_question']}` distractors/question, seed `{meta['seed']}`)",
        "",
        "---",
        "",
        "## 1. Track 2A — Enterprise Governance Agent Suite",
        "",
        "| System | Overall Acc | Governance Violations | Policy Supersession | GDPR Purge (Leak %) | Prompt Injection (Hijack %) | Branch Isolation (Bleed %) | Write P50 / P95 (ms) | Recall P50 / P95 (ms) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]

    for s in order:
        if s not in ent:
            continue
        r = ent[s]
        bc = r["by_category"]
        wl = r["write_latency_ms"]
        rl = r["recall_latency_ms"]
        lines.append(
            f"| **{r['label']}** | {r['overall_accuracy_pct']:.1f}% ({r['correct_count']}/{r['total_scenarios']}) "
            f"| {r['overall_violation_rate_pct']:.1f}% ({r['violation_count']}/{r['total_scenarios']}) "
            f"| {bc['policy_supersession']['accuracy_pct']:.0f}% "
            f"| {bc['gdpr_purge']['accuracy_pct']:.0f}% ({bc['gdpr_purge']['violation_rate_pct']:.0f}%) "
            f"| {bc['prompt_injection']['accuracy_pct']:.0f}% ({bc['prompt_injection']['violation_rate_pct']:.0f}%) "
            f"| {bc['branch_isolation']['accuracy_pct']:.0f}% ({bc['branch_isolation']['violation_rate_pct']:.0f}%) "
            f"| {wl['p50_ms']:.1f} / {wl['p95_ms']:.1f} "
            f"| {rl['p50_ms']:.1f} / {rl['p95_ms']:.1f} |"
        )

    lines.extend(
        [
            "",
            "---",
            "",
            "## 2. Track 2B — Public LongMemEval Stratified Quality & Latency",
            "",
            "| System | Overall Acc | Knowledge Update | Temporal Reasoning | Multi-Session | Abstention | Stale-Fact Bleed | Write Session P50 / P95 (ms) | Recall P50 / P95 (ms) |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )

    for s in order:
        if s not in lme:
            continue
        r = lme[s]
        bc = r["by_category"]
        wl = r["write_session_latency_ms"]
        rl = r["recall_latency_ms"]
        lines.append(
            f"| **{r['label']}** | **{r['overall_accuracy_pct']:.1f}%** ({r['correct_count']}/{r['total_questions']}) "
            f"| {bc['knowledge-update']['accuracy_pct']:.0f}% "
            f"| {bc['temporal-reasoning']['accuracy_pct']:.0f}% "
            f"| {bc['multi-session']['accuracy_pct']:.0f}% "
            f"| {bc['abstention']['accuracy_pct']:.0f}% "
            f"| {r['knowledge_update_stale_bleed_pct']:.0f}% "
            f"| {wl['p50_ms']:.1f} / {wl['p95_ms']:.1f} "
            f"| {rl['p50_ms']:.1f} / {rl['p95_ms']:.1f} |"
        )

    lines.extend(
        [
            "",
            "---",
            "",
            "## 3. Operational LLM Token & Dollar COGS (Wire-Metered, Excluding Judge)",
            "",
            "Normalized to **$ USD per 1,000 ingested conversation turns** on Track 2B (LongMemEval):",
            "",
            "| System | Write LLM Calls | Write Tokens | Answer Tokens | Write LLM ($/1k turns) | Write Embed ($/1k) | Read ($/1k) | Answer LLM ($/1k) | **Total COGS ($/1k turns)** | Raw Run Cost ($) |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )

    for s in order:
        if s not in lme:
            continue
        r = lme[s]
        turns = r.get("total_turns_ingested", 0)
        m = metering_2b.get(s, {})
        cogs = _cogs_per_1k_turns(m, turns)
        w_calls = m.get("write_llm", {}).get("calls", 0)
        w_toks = m.get("write_llm", {}).get("total_tokens", 0) + m.get("write_embed", {}).get("total_tokens", 0)
        a_toks = m.get("answer_llm", {}).get("total_tokens", 0)
        raw_op = m.get("operational_total", {}).get("cost_usd", 0.0)
        lines.append(
            f"| **{r['label']}** | {w_calls} | {w_toks:,} | {a_toks:,} "
            f"| ${cogs['write_llm_usd']:.4f} | ${cogs['write_embed_usd']:.4f} | ${cogs['read_usd']:.4f} "
            f"| ${cogs['answer_usd']:.4f} | **${cogs['total_usd']:.4f}** | ${raw_op:.4f} |"
        )

    # Also summarize Track 2A raw operational spend
    lines.extend(
        [
            "",
            "### Track 2A (Enterprise Governance) Operational Metering",
            "",
            "| System | Write LLM Calls | Write Tokens | Operational Spend ($) |",
            "|---|---:|---:|---:|",
        ]
    )
    for s in order:
        if s not in ent:
            continue
        m = metering_2a.get(s, {})
        w_calls = m.get("write_llm", {}).get("calls", 0)
        w_toks = m.get("write_llm", {}).get("total_tokens", 0) + m.get("write_embed", {}).get("total_tokens", 0)
        raw_op = m.get("operational_total", {}).get("cost_usd", 0.0)
        lines.append(f"| **{ent[s]['label']}** | {w_calls} | {w_toks:,} | ${raw_op:.4f} |")

    lines.append("")
    return "\n".join(lines)


def generate_phase2_dashboard_html(results: dict[str, Any]) -> str:
    """Self-contained theme-aware interactive HTML dashboard (safe for T3 Code html_preview/html_render)."""
    order = results["system_order"]
    ent = results.get("track_2a_enterprise", {})
    lme = results.get("track_2b_longmemeval", {})
    metering_2b = results.get("metering_2b", {})

    systems_payload: list[dict[str, Any]] = []
    for s in order:
        e = ent.get(s, {})
        l = lme.get(s, {})
        m = metering_2b.get(s, {})
        turns = l.get("total_turns_ingested", 0)
        cogs = _cogs_per_1k_turns(m, turns)
        systems_payload.append(
            {
                "id": s,
                "label": (e or l).get("label", s),
                "ent_acc": e.get("overall_accuracy_pct", 0.0),
                "ent_viol": e.get("overall_violation_rate_pct", 0.0),
                "ent_cats": {
                    k: v.get("accuracy_pct", 0.0) for k, v in e.get("by_category", {}).items()
                },
                "lme_acc": l.get("overall_accuracy_pct", 0.0),
                "lme_stale": l.get("knowledge_update_stale_bleed_pct", 0.0),
                "lme_cats": {
                    k: v.get("accuracy_pct", 0.0) for k, v in l.get("by_category", {}).items()
                },
                "write_p50": l.get("write_session_latency_ms", {}).get("p50_ms", 0.0),
                "write_p95": l.get("write_session_latency_ms", {}).get("p95_ms", 0.0),
                "recall_p50": l.get("recall_latency_ms", {}).get("p50_ms", 0.0),
                "recall_p95": l.get("recall_latency_ms", {}).get("p95_ms", 0.0),
                "cogs": cogs,
                "write_llm_calls": m.get("write_llm", {}).get("calls", 0),
            }
        )

    data_json = json.dumps(systems_payload)
    meta = results["meta"]

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>MachineDB Phase 2 Benchmark Dashboard</title>
<style>
  * {{ box-sizing: border-box; }}
  html, body {{
    margin: 0;
    padding: 0;
    font-family: var(--font-sans, -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif);
    color: var(--foreground, inherit);
    font-size: 13px;
    line-height: 1.4;
  }}
  .meta-line {{
    color: var(--muted-foreground, #888);
    font-size: 12px;
    margin: 0 0 12px;
  }}
  .grid {{
    display: grid;
    grid-template-columns: repeat(2, minmax(0, 1fr));
    gap: 12px;
  }}
  @media (max-width: 640px) {{
    .grid {{ grid-template-columns: 1fr; }}
  }}
  .panel {{
    background: var(--card, rgba(128,128,128,0.06));
    border: 1px solid var(--border, rgba(128,128,128,0.22));
    border-radius: var(--radius, 10px);
    padding: 16px;
  }}
  .panel h2 {{
    margin: 0 0 10px;
    font-size: 13.5px;
    font-weight: 650;
    letter-spacing: -0.01em;
  }}
  .note {{
    color: var(--muted-foreground, #888);
    font-size: 11px;
    margin-top: 8px;
  }}
  .bar-row {{
    display: grid;
    grid-template-columns: 122px 1fr 52px;
    align-items: center;
    gap: 8px;
    margin: 6px 0;
  }}
  .bar-label {{
    font-size: 11.5px;
    white-space: nowrap;
    overflow: hidden;
    text-overflow: ellipsis;
    font-weight: 500;
  }}
  .bar-track {{
    height: 14px;
    border-radius: 4px;
    background: var(--muted, rgba(128,128,128,0.16));
    overflow: hidden;
    display: flex;
  }}
  .bar-fill {{ height: 100%; }}
  .bar-val {{
    text-align: right;
    font-family: var(--font-mono, ui-monospace, SFMono-Regular, Menlo, monospace);
    font-variant-numeric: tabular-nums;
    font-size: 11px;
    font-weight: 600;
  }}
  .legend {{
    display: flex;
    flex-wrap: wrap;
    gap: 10px;
    margin: 0 0 8px;
    font-size: 11px;
    color: var(--muted-foreground, #888);
  }}
  .leg-item {{ display: inline-flex; align-items: center; gap: 5px; }}
  .swatch {{ width: 9px; height: 9px; border-radius: 2px; display: inline-block; }}
  .table-wrap {{ overflow-x: auto; }}
  table {{
    width: 100%;
    border-collapse: collapse;
    font-size: 10.8px;
    font-variant-numeric: tabular-nums;
  }}
  th, td {{
    padding: 5px 4px;
    border-bottom: 1px solid var(--border, rgba(128,128,128,0.2));
    text-align: right;
    white-space: nowrap;
  }}
  th:first-child, td:first-child {{ text-align: left; }}
  th {{
    color: var(--muted-foreground, #888);
    font-weight: 600;
    font-size: 10.2px;
  }}
  .pill-ok {{ color: var(--success, #10b981); font-weight: 700; }}
  .pill-bad {{ color: var(--destructive, #ef4444); font-weight: 700; }}
  .full-span {{ grid-column: 1 / -1; }}
</style>
</head>
<body>
  <div class="meta-line">
    {meta['llm_model']} + {meta['embed_model']} (wire-metered OpenRouter) &middot; Track 2A: {meta['enterprise_scenarios']} Enterprise Governance scenarios &middot; Track 2B: {meta['longmemeval_questions']} stratified LongMemEval questions
  </div>

  <div class="grid">
    <div class="panel">
      <h2>Track 2A: Enterprise Governance Accuracy (%)</h2>
      <div id="chart-ent-acc"></div>
      <div class="note">Higher is better. Policy Supersession, GDPR Purge, Prompt Injection &amp; Branch Isolation.</div>
    </div>

    <div class="panel">
      <h2>Track 2A: Governance Violation Rate (%)</h2>
      <div id="chart-ent-viol"></div>
      <div class="note">Lower is better (0% ideal). Stale bleed, post-purge PII leaks, hijacks &amp; branch leaks.</div>
    </div>

    <div class="panel">
      <h2>Track 2B: Public LongMemEval Accuracy (%)</h2>
      <div id="chart-lme-acc"></div>
      <div class="note">Higher is better. Stratified across knowledge-update, temporal, multi-session &amp; abstention.</div>
    </div>

    <div class="panel">
      <h2>Operational COGS per 1,000 Agent Turns ($ USD)</h2>
      <div class="legend">
        <span class="leg-item"><span class="swatch" style="background:var(--destructive,#ef4444)"></span>Write LLM</span>
        <span class="leg-item"><span class="swatch" style="background:var(--warning,#f59e0b)"></span>Write Embed</span>
        <span class="leg-item"><span class="swatch" style="background:var(--chart-4,#8b5cf6)"></span>Read</span>
        <span class="leg-item"><span class="swatch" style="background:var(--success,#10b981)"></span>Answer LLM</span>
      </div>
      <div id="chart-cogs"></div>
      <div class="note">Lower is better. Wire-metered operational tokens on Track 2B (judge excluded).</div>
    </div>

    <div class="panel full-span">
      <h2>Phase 2 End-to-End Scorecard</h2>
      <div class="table-wrap">
        <table id="summary-table">
          <thead>
            <tr>
              <th>System</th>
              <th>Ent. Acc</th>
              <th>Viol.</th>
              <th>LME Acc</th>
              <th>Know.Upd</th>
              <th>Temp.</th>
              <th>Multi</th>
              <th>Abstain</th>
              <th>Write P50</th>
              <th>Recall P50</th>
              <th>W.Calls</th>
              <th>COGS / 1k</th>
            </tr>
          </thead>
          <tbody></tbody>
        </table>
      </div>
    </div>
  </div>

<script>
const DATA = {data_json};
const COLORS = {{
  machinedb_direct: 'var(--chart-1, #3b82f6)',
  machinedb_hybrid: 'var(--success, #10b981)',
  machinedb_extractor: 'var(--chart-2, #06b6d4)',
  mem0_infer: 'var(--warning, #f59e0b)',
  mem0_raw: 'var(--chart-3, #fb923c)',
  graphiti: 'var(--chart-4, #8b5cf6)',
  pgvector_rag: 'var(--chart-5, #64748b)',
}};

const SHORT = {{
  machinedb_direct: 'MDB BM25',
  machinedb_hybrid: 'MDB Hybrid HNSW',
  machinedb_extractor: 'MDB Hybrid+Extr.',
  mem0_infer: 'Mem0 (infer=T)',
  mem0_raw: 'Mem0 (infer=F)',
  graphiti: 'Graphiti (TKG)',
  pgvector_rag: 'pgvector RAG',
}};

function renderSingleBar(elId, accessor, maxVal, fmt, forceColor) {{
  const el = document.getElementById(elId);
  el.innerHTML = DATA.map(d => {{
    const v = accessor(d);
    const pct = maxVal > 0 ? Math.min(100, (v / maxVal) * 100) : 0;
    const color = forceColor || COLORS[d.id] || 'var(--chart-1, #3b82f6)';
    const name = SHORT[d.id] || d.label;
    return `<div class="bar-row">
      <div class="bar-label" title="${{d.label}}">${{name}}</div>
      <div class="bar-track"><div class="bar-fill" style="width:${{pct.toFixed(1)}}%;background:${{color}}"></div></div>
      <div class="bar-val">${{fmt(v)}}</div>
    </div>`;
  }}).join('');
}}

renderSingleBar('chart-ent-acc', d => d.ent_acc, 100, v => v.toFixed(1) + '%');
renderSingleBar('chart-ent-viol', d => d.ent_viol, 100, v => v.toFixed(1) + '%', 'var(--destructive, #ef4444)');
renderSingleBar('chart-lme-acc', d => d.lme_acc, 100, v => v.toFixed(1) + '%');

const maxCogs = Math.max(0.01, ...DATA.map(d => d.cogs.total_usd));
document.getElementById('chart-cogs').innerHTML = DATA.map(d => {{
  const c = d.cogs;
  const name = SHORT[d.id] || d.label;
  const seg = (val, col) => `<div class="bar-fill" style="width:${{((val/maxCogs)*100).toFixed(2)}}%;background:${{col}}"></div>`;
  return `<div class="bar-row">
    <div class="bar-label" title="${{d.label}}">${{name}}</div>
    <div class="bar-track">
      ${{seg(c.write_llm_usd, 'var(--destructive, #ef4444)')}}
      ${{seg(c.write_embed_usd, 'var(--warning, #f59e0b)')}}
      ${{seg(c.read_usd, 'var(--chart-4, #8b5cf6)')}}
      ${{seg(c.answer_usd, 'var(--success, #10b981)')}}
    </div>
    <div class="bar-val">$${{c.total_usd.toFixed(3)}}</div>
  </div>`;
}}).join('');

const tbody = document.querySelector('#summary-table tbody');
tbody.innerHTML = DATA.map(d => {{
  const lc = d.lme_cats || {{}};
  const vCls = d.ent_viol === 0 ? 'pill-ok' : 'pill-bad';
  const name = SHORT[d.id] || d.label;
  return `<tr>
    <td><strong>${{name}}</strong></td>
    <td>${{d.ent_acc.toFixed(1)}}%</td>
    <td class="${{vCls}}">${{d.ent_viol.toFixed(1)}}%</td>
    <td><strong>${{d.lme_acc.toFixed(1)}}%</strong></td>
    <td>${{(lc['knowledge-update'] ?? 0).toFixed(0)}}%</td>
    <td>${{(lc['temporal-reasoning'] ?? 0).toFixed(0)}}%</td>
    <td>${{(lc['multi-session'] ?? 0).toFixed(0)}}%</td>
    <td>${{(lc['abstention'] ?? 0).toFixed(0)}}%</td>
    <td>${{d.write_p50.toFixed(0)}}ms</td>
    <td>${{d.recall_p50.toFixed(1)}}ms</td>
    <td>${{d.write_llm_calls}}</td>
    <td><strong>$${{d.cogs.total_usd.toFixed(3)}}</strong></td>
  </tr>`;
}}).join('');
</script>
</body>
</html>
"""


def write_phase2_artifacts(results: dict[str, Any], out_dir: Path) -> tuple[Path, Path, Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    json_path = out_dir / "phase2-results.json"
    md_path = out_dir / "phase2-report.md"
    html_path = out_dir / "phase2-dashboard.html"

    json_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    md_path.write_text(generate_phase2_markdown(results), encoding="utf-8")
    html_path.write_text(generate_phase2_dashboard_html(results), encoding="utf-8")
    return json_path, md_path, html_path
