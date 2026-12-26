"""CacheToll CLI (``cachetoll`` / ``ct``) with atomic safe writes and input-overwrite protection."""

from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path
from typing import Annotated

import typer
from rich.console import Console
from rich.markup import escape

from cachetoll.bench.suite import run_benchmark
from cachetoll.demo import run_demo
from cachetoll.lint.ast_linter import lint_path
from cachetoll.models import CachePolicy
from cachetoll.opt.optimizer import compare_policy_regression, optimize_workload
from cachetoll.report.html_report import render_optimization_html
from cachetoll.report.sarif import lint_report_to_sarif
from cachetoll.report.terminal import (
    print_bench_summary,
    print_lint_report,
    print_optimization_report,
    print_replay_report,
)
from cachetoll.rules.loader import (
    UnsupportedModelError,
    list_supported_models,
    load_rulepack_from_path,
)
from cachetoll.sim.replay import (
    PolicyValidationError,
    load_trace_jsonl,
    replay_observed_trace,
    replay_trace,
)

app = typer.Typer(
    name="cachetoll",
    help="Offline prompt-cache cost simulator, provably optimal mixed-TTL breakpoint compiler, and tiered AST cache-buster linter.",
    no_args_is_help=True,
    add_completion=False,
)
console = Console()


def _validate_io_paths(
    inputs: list[Path | None],
    outputs: list[tuple[str, Path | None]],
) -> None:
    """Reject any output path colliding with an input path or another output path before writing."""
    resolved_inputs: set[Path] = set()
    for p in inputs:
        if p is not None:
            resolved_inputs.add(p.resolve())

    seen_outputs: dict[Path, str] = {}
    for flag, out_p in outputs:
        if out_p is None:
            continue
        res = out_p.resolve()
        if res in resolved_inputs:
            console.print(
                f"[red]Refusing to overwrite input path with {escape(flag)}: {escape(str(out_p))}[/red]"
            )
            raise typer.Exit(code=2)
        if res in seen_outputs:
            console.print(
                f"[red]Output path collision between {escape(seen_outputs[res])} and {escape(flag)}: "
                f"{escape(str(out_p))}[/red]"
            )
            raise typer.Exit(code=2)
        seen_outputs[res] = flag


def _atomic_write_text(path: Path, content: str) -> None:
    """Write ``content`` atomically via temporary sibling file + ``os.replace``."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=".cachetoll_", suffix=".tmp", dir=str(path.parent))
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(content)
        os.replace(tmp_path, path)
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        raise


@app.command()
def demo() -> None:
    """Run a 1-second zero-config demo proving mixed-TTL savings, burst regressions, and AST taint findings."""
    run_demo(console=console)


@app.command()
def lint(
    target: Annotated[
        Path, typer.Argument(help="Python file or directory to statically lint (zero execution).")
    ],
    sarif: Annotated[
        Path | None, typer.Option("--sarif", help="Write SARIF 2.1.0 JSON report.")
    ] = None,
    json_out: Annotated[
        Path | None, typer.Option("--json-out", help="Write LintReport JSON.")
    ] = None,
    fail_on_maybe: Annotated[
        bool, typer.Option("--fail-on-maybe", help="Also exit non-zero on MAYBE-tier findings.")
    ] = False,
) -> None:
    """Statically lint Python prompt builders for cache-busting patterns (BUSTS / MAYBE / UNKNOWN)."""
    if not target.exists():
        console.print(f"[red]Target path not found: {escape(str(target))}[/red]")
        raise typer.Exit(code=2)
    _validate_io_paths([target], [("--sarif", sarif), ("--json-out", json_out)])
    report = lint_path(target)
    print_lint_report(report, console=console)
    if sarif is not None:
        _atomic_write_text(sarif, json.dumps(lint_report_to_sarif(report), indent=2))
    if json_out is not None:
        _atomic_write_text(json_out, report.model_dump_json(indent=2))
    if report.busts_count > 0 or (fail_on_maybe and report.maybe_count > 0):
        raise typer.Exit(code=1)


@app.command()
def replay(
    trace_path: Annotated[Path, typer.Argument(help="Path to JSONL trace file.")],
    model: Annotated[
        str, typer.Option("--model", "-m", help="Pinned model ID from rule pack.")
    ] = "claude-sonnet-4-5",
    policy_path: Annotated[
        Path | None, typer.Option("--policy", help="Optional CachePolicy JSON file.")
    ] = None,
    rulepack_path: Annotated[
        Path | None, typer.Option("--rulepack", help="Custom versioned rulepack JSON.")
    ] = None,
    json_out: Annotated[
        Path | None, typer.Option("--json-out", help="Write ReplayReport JSON.")
    ] = None,
) -> None:
    """Replay a recorded JSONL trace under a policy (or per-request observed markers) and calibrate usage."""
    _validate_io_paths([trace_path, policy_path, rulepack_path], [("--json-out", json_out)])
    try:
        reqs = load_trace_jsonl(trace_path)
        pack = load_rulepack_from_path(rulepack_path) if rulepack_path else None
        if policy_path is not None:
            pol = CachePolicy.model_validate_json(policy_path.read_text(encoding="utf-8"))
            report = replay_trace(reqs, model_id=model, policy=pol, rulepack=pack)
        else:
            report = replay_observed_trace(reqs, model_id=model, rulepack=pack)
    except (OSError, ValueError, UnsupportedModelError, PolicyValidationError) as exc:
        console.print(f"[red]Error: {escape(str(exc))}[/red]")
        raise typer.Exit(code=2) from exc

    print_replay_report(report, console=console)
    if json_out is not None:
        _atomic_write_text(json_out, report.model_dump_json(indent=2))


@app.command()
def optimize(
    trace_path: Annotated[Path, typer.Argument(help="Path to JSONL trace file.")],
    model: Annotated[
        str, typer.Option("--model", "-m", help="Pinned model ID from rule pack.")
    ] = "claude-sonnet-4-5",
    rulepack_path: Annotated[
        Path | None, typer.Option("--rulepack", help="Custom versioned rulepack JSON.")
    ] = None,
    json_out: Annotated[
        Path | None, typer.Option("--json-out", help="Write OptimizationReport JSON.")
    ] = None,
    html_out: Annotated[
        Path | None, typer.Option("--html", help="Write zero-CDN HTML comparison report.")
    ] = None,
    policy_out: Annotated[
        Path | None, typer.Option("--policy-out", help="Write optimal CachePolicy JSON.")
    ] = None,
) -> None:
    """Compute the provably optimal mixed-TTL breakpoint policy and compare against all baselines."""
    _validate_io_paths(
        [trace_path, rulepack_path],
        [("--json-out", json_out), ("--html", html_out), ("--policy-out", policy_out)],
    )
    try:
        reqs = load_trace_jsonl(trace_path)
        pack = load_rulepack_from_path(rulepack_path) if rulepack_path else None
        report = optimize_workload(
            reqs, model_id=model, workload_name=trace_path.name, rulepack=pack
        )
    except (OSError, ValueError, UnsupportedModelError, PolicyValidationError) as exc:
        console.print(f"[red]Error: {escape(str(exc))}[/red]")
        raise typer.Exit(code=2) from exc

    print_optimization_report(report, console=console)
    if json_out is not None:
        _atomic_write_text(json_out, report.model_dump_json(indent=2))
    if html_out is not None:
        _atomic_write_text(html_out, render_optimization_html(report))
    if policy_out is not None:
        _atomic_write_text(policy_out, report.optimal_policy.model_dump_json(indent=2))


@app.command()
def check(
    trace_path: Annotated[Path, typer.Argument(help="Path to JSONL trace file.")],
    baseline: Annotated[Path, typer.Option("--baseline", help="Baseline CachePolicy JSON file.")],
    candidate: Annotated[
        Path, typer.Option("--candidate", help="Candidate CachePolicy JSON file.")
    ],
    model: Annotated[
        str, typer.Option("--model", "-m", help="Pinned model ID.")
    ] = "claude-sonnet-4-5",
    max_regression_pct: Annotated[
        float,
        typer.Option("--max-regression-pct", help="Maximum allowed cost increase percentage."),
    ] = 0.0,
) -> None:
    """CI cost-regression gate comparing candidate policy cost against a pinned baseline policy."""
    try:
        reqs = load_trace_jsonl(trace_path)
        base_pol = CachePolicy.model_validate_json(baseline.read_text(encoding="utf-8"))
        cand_pol = CachePolicy.model_validate_json(candidate.read_text(encoding="utf-8"))
        passed, reg_pct, base_rep, cand_rep = compare_policy_regression(
            reqs,
            model_id=model,
            baseline_policy=base_pol,
            candidate_policy=cand_pol,
            max_regression_pct=max_regression_pct,
        )
    except (OSError, ValueError, UnsupportedModelError, PolicyValidationError) as exc:
        console.print(f"[red]Error: {escape(str(exc))}[/red]")
        raise typer.Exit(code=2) from exc

    limit_txt = (
        f"+{max_regression_pct:.2f}%" if max_regression_pct >= 0 else f"{max_regression_pct:.2f}%"
    )
    reg_txt = "INF%" if reg_pct == float("inf") else f"{reg_pct:+.2f}%"
    console.print(
        f"Baseline (${escape(base_rep.total_cost_usd)}) -> Candidate (${escape(cand_rep.total_cost_usd)}): "
        f"[{'green' if passed else 'red'}]{escape(reg_txt)}[/] (limit: {escape(limit_txt)})"
    )
    if not passed:
        raise typer.Exit(code=1)


@app.command()
def bench(
    json_out: Annotated[
        Path | None, typer.Option("--json-out", help="Write BenchSummary JSON.")
    ] = None,
) -> None:
    """Run the calibrated CacheTollBench verification suite."""
    summary = run_benchmark()
    print_bench_summary(summary, console=console)
    if json_out is not None:
        _atomic_write_text(json_out, summary.model_dump_json(indent=2))
    if summary.failed_cases > 0:
        raise typer.Exit(code=1)


@app.command("list-models")
def list_models_cmd() -> None:
    """List all versioned models supported by the bundled provider rule pack."""
    for r in list_supported_models():
        usd_mtok = r.base_input_nanodollars_per_token / 1000.0
        console.print(
            f"  - [cyan]{escape(r.model_id)}[/cyan] ({escape(r.provider)}): min={r.min_cacheable_tokens} tok, "
            f"base=${usd_mtok:.2f}/MTok, max_bp={r.max_breakpoints}, lookback={r.lookback_blocks}"
        )


def main() -> None:
    app()


if __name__ == "__main__":
    main()
