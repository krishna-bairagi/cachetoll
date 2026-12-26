"""Rich terminal formatters for CacheToll with full markup escaping."""

from __future__ import annotations

from rich.console import Console
from rich.markup import escape
from rich.panel import Panel
from rich.table import Table

from cachetoll.models import BenchSummary, LintReport, LintTier, OptimizationReport, ReplayReport
from cachetoll.opt.optimizer import format_policy_summary


def _fmt_signed_pct(val: float) -> str:
    if val > 0:
        return f"+{val:.2f}%"
    if val < 0:
        return f"{val:.2f}%"
    return "0.00%"


def print_replay_report(report: ReplayReport, *, console: Console | None = None) -> None:
    con = console or Console()
    header = (
        f"[bold]Model:[/bold] {escape(report.model_id)}   "
        f"[bold]RulePack:[/bold] {escape(report.rulepack_id)} ({escape(report.rulepack_sha256)})\n"
        f"[bold]Policy:[/bold] {escape(report.policy.name)} ({escape(format_policy_summary(report.policy))})\n"
        f"[bold]Requests:[/bold] {report.request_count}   "
        f"[bold]Hit Rate:[/bold] {report.cache_hit_rate:.1%}   "
        f"[bold]In-Flight Misses:[/bold] {report.concurrent_in_flight_misses}   "
        f"[bold]Base-Tok Equiv:[/bold] {report.total_base_token_equivalents:,.1f}   "
        f"[bold]Total Cost:[/bold] [bold green]${escape(report.total_cost_usd)}[/bold green]\n"
        f"[bold]Calibration:[/bold] {escape(report.calibration_status.value.upper())}"
    )
    con.print(Panel(header, title="CacheToll Replay Report", border_style="cyan"))


def print_optimization_report(
    report: OptimizationReport, *, console: Console | None = None
) -> None:
    con = console or Console()
    cert = (
        "[green]CERTIFIED[/green]"
        if report.savings_certified
        else f"[yellow]{escape(report.calibration_status.value.upper())}[/yellow]"
    )
    pol_str = escape(format_policy_summary(report.optimal_policy))
    header = (
        f"[bold]Workload:[/bold] {escape(report.workload_name)}   "
        f"[bold]Model:[/bold] {escape(report.model_id)}   "
        f"[bold]RulePack:[/bold] {escape(report.rulepack_sha256)}\n"
        f"[bold]Optimality:[/bold] [cyan]{escape(report.optimality_status.value.upper())}[/cyan] "
        f"({report.policies_evaluated:,} legal policies evaluated over {report.eligible_boundaries} boundaries)   "
        f"[bold]Certificate:[/bold] {cert}\n"
        f"[bold]Optimal Policy:[/bold] [bold green]{pol_str}[/bold green]   "
        f"[bold]Cost:[/bold] ${escape(report.optimal_replay.total_cost_usd)} "
        f"({report.optimal_replay.total_base_token_equivalents:,.1f} base-tok equiv)\n"
        f"[bold]Savings vs No-Cache:[/bold] {report.savings_vs_no_cache_pct:.2f}%   "
        f"[bold]Savings vs Best Uniform TTL:[/bold] [bold green]{report.savings_vs_best_uniform_pct:.2f}%[/bold green]   "
        f"[bold]Time:[/bold] {report.duration_ms:.1f} ms"
    )
    con.print(Panel(header, title="CacheToll Optimal Policy Report", border_style="green"))

    table = Table(
        title="Baseline Comparison (Exact Integer Arithmetic)",
        show_header=True,
        header_style="bold cyan",
    )
    table.add_column("Strategy")
    table.add_column("Policy")
    table.add_column("Base-Tok Equiv")
    table.add_column("Total Cost (USD)")
    table.add_column("Hit Rate")
    table.add_column("vs Optimal")

    for b in report.baselines:
        delta_txt = _fmt_signed_pct(b.delta_vs_optimal_pct)
        if b.delta_vs_optimal_pct > 0:
            delta_cell = f"[yellow]{delta_txt}[/yellow]"
        elif b.delta_vs_optimal_pct < 0:
            delta_cell = f"[red]{delta_txt}[/red]"
        else:
            delta_cell = "[green]0.00%[/green]"
        table.add_row(
            escape(b.strategy_name),
            escape(format_policy_summary(b.policy)),
            f"{b.total_base_token_equivalents:,.1f}",
            f"${escape(b.total_cost_usd)}",
            f"{b.cache_hit_rate:.1%}",
            delta_cell,
        )
    table.add_row(
        "[bold green]optimal_mixed_ttl[/bold green]",
        f"[bold green]{pol_str}[/bold green]",
        f"[bold green]{report.optimal_replay.total_base_token_equivalents:,.1f}[/bold green]",
        f"[bold green]${escape(report.optimal_replay.total_cost_usd)}[/bold green]",
        f"[bold green]{report.optimal_replay.cache_hit_rate:.1%}[/bold green]",
        "[bold green]OPTIMAL[/bold green]",
    )
    con.print(table)
    for note in report.notes:
        con.print(f"[yellow]Note:[/yellow] {escape(note)}")


def print_lint_report(report: LintReport, *, console: Console | None = None) -> None:
    con = console or Console()
    header = (
        f"[bold]Files Scanned:[/bold] {report.files_scanned}   "
        f"[bold red]BUSTS:[/bold red] {report.busts_count}   "
        f"[bold yellow]MAYBE:[/bold yellow] {report.maybe_count}   "
        f"[bold cyan]UNKNOWN:[/bold cyan] {report.unknown_count}   "
        f"[bold]Time:[/bold] {report.duration_ms:.1f} ms"
    )
    con.print(
        Panel(header, title="CacheToll Non-Executing AST Taint Linter", border_style="magenta")
    )
    if not report.findings:
        con.print("[green]No static prompt-cache busting patterns detected.[/green]")
        return
    table = Table(show_header=True, header_style="bold cyan")
    table.add_column("Tier")
    table.add_column("Location")
    table.add_column("Rule")
    table.add_column("Summary")
    colors = {LintTier.BUSTS: "red", LintTier.MAYBE: "yellow", LintTier.UNKNOWN: "cyan"}
    for f in report.findings:
        c = colors[f.tier]
        table.add_row(
            f"[{c}]{f.tier.value.upper()}[/{c}]",
            escape(f"{f.file_path}:{f.line}:{f.col + 1}"),
            escape(f.rule_id),
            escape(f.summary),
        )
    con.print(table)


def print_bench_summary(summary: BenchSummary, *, console: Console | None = None) -> None:
    con = console or Console()
    con.print(
        Panel(
            f"[bold]Cases:[/bold] {summary.total_cases}   "
            f"[bold]Passed:[/bold] [green]{summary.passed_cases}[/green]   "
            f"[bold]Failed:[/bold] {summary.failed_cases}   "
            f"[bold]Accuracy:[/bold] {summary.accuracy:.1%}   "
            f"[bold]Time:[/bold] {summary.total_duration_ms:.1f} ms",
            title="CacheTollBench Calibration Summary",
            border_style="green",
        )
    )
    table = Table(show_header=True, header_style="bold cyan")
    table.add_column("Case ID")
    table.add_column("Category")
    table.add_column("Pass")
    table.add_column("Details")
    for c in summary.cases:
        table.add_row(
            escape(c.case_id),
            escape(c.category),
            "[green]YES[/green]" if c.passed else "[red]NO[/red]",
            escape(c.details),
        )
    con.print(table)
