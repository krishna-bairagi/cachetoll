"""Zero-CDN standalone HTML Cost & Breakpoint Comparison Report."""

from __future__ import annotations

import html

from cachetoll.models import CalibrationStatus, OptimizationReport
from cachetoll.opt.optimizer import format_policy_summary


def _fmt_signed_pct(val: float) -> str:
    if val > 0:
        return f"+{val:.2f}%"
    if val < 0:
        return f"{val:.2f}%"
    return "0.00%"


def render_optimization_html(report: OptimizationReport) -> str:
    """Render a self-contained, zero-CDN HTML cost-comparison report with strict HTML escaping."""
    rows: list[str] = []
    for b in report.baselines:
        rows.append(
            f"<tr><td>{html.escape(b.strategy_name)}</td>"
            f"<td><code>{html.escape(format_policy_summary(b.policy))}</code></td>"
            f"<td>{b.total_base_token_equivalents:,.1f}</td>"
            f"<td>${html.escape(b.total_cost_usd)}</td>"
            f"<td>{b.cache_hit_rate:.1%}</td>"
            f"<td>{html.escape(_fmt_signed_pct(b.delta_vs_optimal_pct))}</td></tr>"
        )
    rows.append(
        f'<tr class="opt"><td><strong>optimal_mixed_ttl</strong></td>'
        f"<td><code>{html.escape(format_policy_summary(report.optimal_policy))}</code></td>"
        f"<td><strong>{report.optimal_replay.total_base_token_equivalents:,.1f}</strong></td>"
        f"<td><strong>${html.escape(report.optimal_replay.total_cost_usd)}</strong></td>"
        f"<td><strong>{report.optimal_replay.cache_hit_rate:.1%}</strong></td>"
        f'<td><strong class="green">OPTIMAL</strong></td></tr>'
    )

    cert_label = (
        "CERTIFIED"
        if report.savings_certified
        else f"WITHHELD ({report.calibration_status.value.upper()})"
    )
    cert_cls = "green" if report.savings_certified else "warn"

    banner_html = ""
    if not report.savings_certified or report.caching_hurts_warning:
        warn_cls = (
            "danger"
            if report.calibration_status == CalibrationStatus.DIVERGENT_WITHHELD
            else "warn-box"
        )
        notes_li = "".join(f"<li>{html.escape(n)}</li>" for n in report.notes)
        banner_html = (
            f'<section class="card {warn_cls}">'
            f"<strong>Certificate Status: {html.escape(cert_label)}</strong>"
            f"<ul>{notes_li}</ul>"
            f"</section>"
        )
    elif report.notes:
        notes_li = "".join(f"<li>{html.escape(n)}</li>" for n in report.notes)
        banner_html = f'<section class="card"><strong>Notes</strong><ul>{notes_li}</ul></section>'

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>CacheToll Report — {html.escape(report.workload_name)}</title>
<style>
  :root {{ --bg:#0d1117; --card:#161b22; --border:#30363d; --fg:#e6edf3; --muted:#8b949e; --green:#3fb950; --warn:#d29922; --red:#f85149; }}
  body {{ margin:0; padding:32px; background:var(--bg); color:var(--fg); font-family: ui-sans-serif, system-ui, sans-serif; }}
  .wrap {{ max-width:980px; margin:0 auto; display:grid; gap:18px; }}
  .card {{ background:var(--card); border:1px solid var(--border); border-radius:10px; padding:20px 24px; }}
  .warn-box {{ border-color:var(--warn); }}
  .danger {{ border-color:var(--red); }}
  h1 {{ margin:0 0 8px; font-size:22px; }}
  .stats {{ display:flex; flex-wrap:wrap; gap:16px; color:var(--muted); font-size:14px; }}
  table {{ width:100%; border-collapse:collapse; font-size:14px; }}
  th, td {{ text-align:left; padding:9px 10px; border-bottom:1px solid var(--border); }}
  tr.opt {{ background:rgba(63,185,80,0.08); }}
  .green {{ color:var(--green); }}
  .warn {{ color:var(--warn); }}
</style>
</head>
<body>
<div class="wrap">
  <section class="card">
    <h1>CacheToll Optimization Report: <code>{html.escape(report.workload_name)}</code></h1>
    <div class="stats">
      <span>Model: <strong>{html.escape(report.model_id)}</strong></span>
      <span>RulePack: <strong>{html.escape(report.rulepack_sha256)}</strong></span>
      <span>Optimality: <strong>{html.escape(report.optimality_status.value.upper())}</strong></span>
      <span>Calibration: <strong>{html.escape(report.calibration_status.value.upper())}</strong></span>
      <span>Certificate: <strong class="{cert_cls}">{html.escape(cert_label)}</strong></span>
      <span>Policies Evaluated: <strong>{report.policies_evaluated:,}</strong></span>
      <span>Savings vs No-Cache: <strong class="{cert_cls}">{report.savings_vs_no_cache_pct:.2f}%</strong></span>
      <span>Savings vs Best Uniform: <strong class="{cert_cls}">{report.savings_vs_best_uniform_pct:.2f}%</strong></span>
    </div>
  </section>
  {banner_html}
  <section class="card">
    <table>
      <thead><tr><th>Strategy</th><th>Policy</th><th>Base-Tok Equiv</th><th>Cost (USD)</th><th>Hit Rate</th><th>vs Optimal</th></tr></thead>
      <tbody>{"".join(rows)}</tbody>
    </table>
  </section>
</div>
</body>
</html>
"""
