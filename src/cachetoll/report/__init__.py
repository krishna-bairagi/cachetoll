"""Rich terminal, SARIF 2.1.0, and zero-CDN standalone HTML reporters for CacheToll."""

from cachetoll.report.html_report import render_optimization_html
from cachetoll.report.sarif import lint_report_to_sarif
from cachetoll.report.terminal import (
    print_bench_summary,
    print_lint_report,
    print_optimization_report,
    print_replay_report,
)

__all__ = [
    "lint_report_to_sarif",
    "print_bench_summary",
    "print_lint_report",
    "print_optimization_report",
    "print_replay_report",
    "render_optimization_html",
]
