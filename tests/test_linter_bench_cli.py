"""Tests for non-executing AST linter, SARIF/HTML reports, CacheTollBench, CLI, and zero-pytest runtime."""

from __future__ import annotations

import ast
import json
from pathlib import Path

from typer.testing import CliRunner

from cachetoll.bench.suite import build_mixed_ttl_workload, run_benchmark
from cachetoll.cli import app
from cachetoll.lint.ast_linter import lint_path, lint_source
from cachetoll.models import CachePolicy, LintTier
from cachetoll.opt.optimizer import optimize_workload
from cachetoll.report.html_report import render_optimization_html
from cachetoll.report.sarif import lint_report_to_sarif
from cachetoll.sim.replay import replay_trace

runner = CliRunner()


def test_ast_linter_never_executes_target_code(tmp_path: Path) -> None:
    """Security invariant: linting hostile Python code with side effects NEVER executes it."""
    sentinel = tmp_path / "must_not_exist.txt"
    hostile = tmp_path / "hostile_prompt.py"
    hostile.write_text(
        f"import datetime, pathlib\n"
        f"pathlib.Path({str(sentinel)!r}).write_text('PWNED')\n"
        f"raise SystemExit(99)\n"
        f"def build_system_prompt():\n"
        f"    return f'now={{datetime.datetime.now()}}'\n",
        encoding="utf-8",
    )
    rep = lint_path(hostile)
    assert not sentinel.exists()
    assert rep.files_scanned == 1
    assert rep.busts_count >= 1


def test_ast_linter_api_sink_inside_neutral_function() -> None:
    """Neutrally named function proves API-call sink detection itself fires at exact lines/rules."""
    src = """import datetime, json, os, uuid
from pathlib import Path

def handle_request(client, tools_dict, tpl_path):
    rid = uuid.uuid4()
    header = f"t={datetime.datetime.now()} id={rid}"
    spec = json.dumps(tools_dict)
    ext = Path(tpl_path).read_text()
    resp = client.messages.create(system=header + ext, tools=spec)
    return resp
"""
    findings = lint_source(src, file_path="handler.py")
    # Every finding MUST be anchored on the API call line (line 9), NOT on neutral variable assignments!
    assert findings, "Expected API-sink findings on neutral function"
    assert all(f.line == 9 for f in findings), [(f.line, f.rule_id, f.summary) for f in findings]
    tiers = {f.tier for f in findings}
    assert LintTier.BUSTS in tiers
    assert LintTier.MAYBE in tiers
    assert LintTier.UNKNOWN in tiers


def test_ast_linter_syntax_error_is_unknown_never_clean() -> None:
    findings = lint_source("def broken(:\n    pass\n", file_path="broken.py")
    assert len(findings) == 1
    assert findings[0].tier == LintTier.UNKNOWN
    assert findings[0].rule_id == "syntax_error"


def test_sarif_exact_columns_and_zero_cdn_html_escaping(tmp_path: Path) -> None:
    target = tmp_path / "a b#prompt.py"
    target.write_text(
        "import time\né = 1; prompt = str(time.time())\n",
        encoding="utf-8",
    )
    lrep = lint_path(target)
    sarif = lint_report_to_sarif(lrep)
    assert sarif["version"] == "2.1.0"
    assert sarif["runs"][0]["tool"]["driver"]["name"] == "cachetoll"
    res = sarif["runs"][0]["results"][0]
    assert res["level"] == "error"
    loc = res["locations"][0]["physicalLocation"]
    # URI percent-encodes space and #
    assert "%20" in loc["artifactLocation"]["uri"]
    assert "%23" in loc["artifactLocation"]["uri"]
    # Exact 1-based Unicode character column of `time.time()` on `é = 1; prompt = str(time.time())` (index 20 -> col 21)
    assert loc["region"]["startLine"] == 2
    assert loc["region"]["startColumn"] == 21

    reqs = build_mixed_ttl_workload(timestamps_s=[0, 60, 600, 660, 1200, 1260])
    orep = optimize_workload(
        reqs, model_id="claude-sonnet-4-5", workload_name="<script>alert(1)</script>"
    )
    html_out = render_optimization_html(orep)
    assert "<script>alert(1)</script>" not in html_out
    assert "&lt;script&gt;alert(1)&lt;/script&gt;" in html_out
    assert "WITHHELD (UNVERIFIED_NO_USAGE)" in html_out
    assert "https://" not in html_out
    assert "http://" not in html_out


def test_full_25_case_cachetoll_bench() -> None:
    summary = run_benchmark()
    assert summary.total_cases == 25
    assert summary.failed_cases == 0, [c for c in summary.cases if not c.passed]
    assert summary.passed_cases == 25
    assert summary.accuracy == 1.0


def test_cli_end_to_end_artifact_consistency_and_rendering(tmp_path: Path) -> None:
    # 1. demo (verifies Rich does NOT drop [last] from block[last]=5m!)
    res_demo = runner.invoke(app, ["demo"], env={"COLUMNS": "140"})
    assert res_demo.exit_code == 0
    assert "CacheToll" in res_demo.output
    assert "block[last]=5m" in res_demo.output

    # 2. list-models (verifies official Opus $5/MTok & 4096 min)
    res_models = runner.invoke(app, ["list-models"])
    assert res_models.exit_code == 0
    assert "claude-sonnet-4-5" in res_models.output
    assert "claude-opus-4-5" in res_models.output
    assert "$5.00/MTok" in res_models.output

    # 3. bench
    bench_json = tmp_path / "bench.json"
    res_bench = runner.invoke(app, ["bench", "--json-out", str(bench_json)])
    assert res_bench.exit_code == 0
    bench_data = json.loads(bench_json.read_text(encoding="utf-8"))
    assert bench_data["passed_cases"] == 25

    # 4. optimize + replay + artifact cross-consistency
    trace_file = tmp_path / "spaced.jsonl"
    reqs = build_mixed_ttl_workload(timestamps_s=[0, 60, 600, 660, 1200, 1260])
    trace_file.write_text("\n".join(r.model_dump_json() for r in reqs) + "\n", encoding="utf-8")

    opt_json = tmp_path / "opt.json"
    opt_html = tmp_path / "opt.html"
    opt_pol = tmp_path / "opt_policy.json"
    res_opt = runner.invoke(
        app,
        [
            "optimize",
            str(trace_file),
            "--model",
            "unit-1x-model",
            "--json-out",
            str(opt_json),
            "--html",
            str(opt_html),
            "--policy-out",
            str(opt_pol),
        ],
    )
    assert res_opt.exit_code == 0
    opt_data = json.loads(opt_json.read_text(encoding="utf-8"))
    exported_pol = CachePolicy.model_validate_json(opt_pol.read_text(encoding="utf-8"))
    replayed = replay_trace(reqs, model_id="unit-1x-model", policy=exported_pol, calibrate=False)
    assert replayed.total_cost_nanodollars == opt_data["optimal_replay"]["total_cost_nanodollars"]
    assert "$0.058400" in opt_html.read_text(encoding="utf-8")

    res_rep = runner.invoke(
        app,
        ["replay", str(trace_file), "--model", "unit-1x-model", "--policy", str(opt_pol)],
    )
    assert res_rep.exit_code == 0
    assert "$0.058400" in res_rep.output
    assert "CacheToll Replay Report" in res_rep.output

    # Regression check: optimal -> no_cache must fail CI gate!
    no_cache_pol = tmp_path / "nocache.json"
    no_cache_pol.write_text(
        CachePolicy(name="no_cache", breakpoints=[]).model_dump_json(), encoding="utf-8"
    )
    res_chk_fail = runner.invoke(
        app,
        [
            "check",
            str(trace_file),
            "--baseline",
            str(opt_pol),
            "--candidate",
            str(no_cache_pol),
            "--model",
            "unit-1x-model",
            "--max-regression-pct",
            "5.0",
        ],
    )
    assert res_chk_fail.exit_code == 1

    # Same policy -> same policy passes CI gate!
    res_chk_ok = runner.invoke(
        app,
        [
            "check",
            str(trace_file),
            "--baseline",
            str(opt_pol),
            "--candidate",
            str(opt_pol),
            "--model",
            "unit-1x-model",
        ],
    )
    assert res_chk_ok.exit_code == 0

    # 5. lint with SARIF output (exits 1 on BUSTS finding)
    bad_py = tmp_path / "bad_prompt.py"
    bad_py.write_text(
        "import uuid\ndef build_system_prompt():\n    return f'id={uuid.uuid4()}'\n",
        encoding="utf-8",
    )
    sarif_out = tmp_path / "lint.sarif"
    res_lint = runner.invoke(app, ["lint", str(bad_py), "--sarif", str(sarif_out)])
    assert res_lint.exit_code == 1
    assert sarif_out.exists()
    assert json.loads(sarif_out.read_text(encoding="utf-8"))["version"] == "2.1.0"

    # Clean file exits 0
    clean_py = tmp_path / "clean_prompt.py"
    clean_py.write_text(
        "import json\ndef build_tools_schema(d):\n    return json.dumps(d, sort_keys=True)\n",
        encoding="utf-8",
    )
    res_clean = runner.invoke(app, ["lint", str(clean_py)])
    assert res_clean.exit_code == 0


def test_runtime_core_never_imports_pytest() -> None:
    """Core runtime modules under src/cachetoll/ must never import pytest."""
    src_root = Path(__file__).resolve().parents[1] / "src" / "cachetoll"
    for py_file in src_root.rglob("*.py"):
        tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert alias.name != "pytest" and not alias.name.startswith("pytest."), py_file
            elif isinstance(node, ast.ImportFrom) and node.module:
                assert node.module != "pytest" and not node.module.startswith("pytest."), py_file
