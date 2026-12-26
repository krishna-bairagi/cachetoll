"""Zero-config 1-second CacheToll demo showcasing mixed-TTL wins, timing regressions, and AST taint."""

from __future__ import annotations

from rich.console import Console
from rich.panel import Panel

from cachetoll.bench.suite import build_mixed_ttl_workload
from cachetoll.lint.ast_linter import lint_source
from cachetoll.models import LintReport, LintTier
from cachetoll.opt.optimizer import optimize_workload
from cachetoll.report.terminal import print_lint_report, print_optimization_report

_DEMO_PY_SNIPPET = """import datetime
import json
import uuid
from pathlib import Path

def build_system_prompt(tools_dict, template_path):
    req_id = uuid.uuid4()
    system_prompt = f"Current time: {datetime.datetime.now()} | req={req_id}"
    tools_json = json.dumps(tools_dict)
    extra_instructions = Path(template_path).read_text()
    return system_prompt + tools_json + extra_instructions
"""


def run_demo(*, console: Console | None = None) -> None:
    """Showcase why universal caching heuristics fail: 17.5% savings on spaced traffic vs +11.5% regression on bursts."""
    con = console or Console()
    con.print(
        Panel(
            "[bold cyan]CacheToll Live Demo[/bold cyan] — Find the cheapest legal way to cache your LLM prompts. "
            "Offline. Exact integer arithmetic. Zero LLM calls.",
            border_style="cyan",
        )
    )

    spaced = build_mixed_ttl_workload(timestamps_s=[0, 60, 600, 660, 1200, 1260])
    rep_spaced = optimize_workload(
        spaced,
        model_id="claude-sonnet-4-5",
        workload_name="Spaced Agent Traffic (0,1,10,11,20,21m)",
    )
    print_optimization_report(rep_spaced, console=con)

    bursty = build_mixed_ttl_workload(timestamps_s=[0, 30, 60, 90, 120, 150])
    rep_bursty = optimize_workload(
        bursty, model_id="claude-sonnet-4-5", workload_name="Bursty Agent Traffic (30s intervals)"
    )
    print_optimization_report(rep_bursty, console=con)

    findings = lint_source(_DEMO_PY_SNIPPET, file_path="demo_agent/prompts.py")
    lrep = LintReport(
        files_scanned=1,
        busts_count=sum(1 for f in findings if f.tier == LintTier.BUSTS),
        maybe_count=sum(1 for f in findings if f.tier == LintTier.MAYBE),
        unknown_count=sum(1 for f in findings if f.tier == LintTier.UNKNOWN),
        findings=findings,
    )
    print_lint_report(lrep, console=con)
