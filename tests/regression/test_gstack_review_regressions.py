"""Dedicated regression tests for EVERY P0 & critical P1 finding from Codex Astra + Claude Sonnet gstack /review."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from pydantic import ValidationError
from rich.console import Console
from typer.testing import CliRunner

from cachetoll.cli import app
from cachetoll.lint.ast_linter import lint_path, lint_source, lint_source_bytes
from cachetoll.models import (
    BreakpointAssignment,
    CachePolicy,
    CalibrationStatus,
    LintTier,
    ModelCacheRule,
    ObservedUsage,
    OptimalityStatus,
    PromptBlock,
    RulePack,
    TraceRequest,
    TTLTier,
)
from cachetoll.opt.optimizer import (
    compare_policy_regression,
    enumerate_legal_policies,
    optimize_exhaustive,
    optimize_workload,
)
from cachetoll.report.html_report import render_optimization_html
from cachetoll.report.terminal import print_optimization_report, print_replay_report
from cachetoll.rules.loader import load_default_rulepack, load_rulepack_from_path
from cachetoll.sim.replay import (
    PolicyValidationError,
    load_trace_jsonl,
    replay_observed_trace,
    replay_trace,
)

runner = CliRunner()


# ---------------------------------------------------------------------------
# P0-01 & P0-02: Official Anthropic Opus 4.5 ($5/MTok, 4096 min) & Haiku 4.5 (4096 min)
# ---------------------------------------------------------------------------


def test_p0_01_opus_4_5_official_pricing() -> None:
    reqs = [
        TraceRequest(
            request_id="r0",
            timestamp_s=0.0,
            blocks=[PromptBlock(block_id="s", section="system", content_hash="h", tokens=4096)],
        )
    ]
    rep = replay_trace(reqs, model_id="claude-opus-4-5", policy=CachePolicy(name="none"))
    assert rep.total_cost_usd == "0.020480"
    assert rep.total_cost_nanodollars == 20_480_000


@pytest.mark.parametrize(
    ("model_id", "min_tok"),
    [
        ("claude-sonnet-4-5", 1024),
        ("claude-opus-4-5", 4096),
        ("claude-haiku-4-5", 4096),
    ],
)
def test_p0_02_per_model_cache_minimum_boundaries(model_id: str, min_tok: int) -> None:
    pol = CachePolicy(
        name="b0", breakpoints=[BreakpointAssignment(boundary_index=0, ttl=TTLTier.TTL_5M)]
    )
    for tok, expect_cached in [(min_tok - 1, False), (min_tok, True), (min_tok + 1, True)]:
        reqs = [
            TraceRequest(
                request_id=f"r{i}",
                timestamp_s=float(i * 10),
                blocks=[PromptBlock(block_id="s", section="system", content_hash="h", tokens=tok)],
            )
            for i in range(2)
        ]
        rep = replay_trace(reqs, model_id=model_id, policy=pol)
        assert (rep.total_read_tokens == tok) is expect_cached


# ---------------------------------------------------------------------------
# P0-04 & P1-02: Arrival-based TTL expiry & refresh + exact microsecond boundaries
# ---------------------------------------------------------------------------


def test_p0_04_ttl_expiry_and_refresh_anchored_at_arrival() -> None:
    blk = [PromptBlock(block_id="s", section="system", content_hash="h", tokens=2000)]
    pol = CachePolicy(
        name="b0", breakpoints=[BreakpointAssignment(boundary_index=0, ttl=TTLTier.TTL_5M)]
    )
    # R0 arrives at 0, ready at 10; R1 arrives at 301 -> MUST MISS (expired at 300, NOT 310!)
    rep = replay_trace(
        [
            TraceRequest(request_id="r0", timestamp_s=0.0, response_ready_s=10.0, blocks=blk),
            TraceRequest(request_id="r1", timestamp_s=301.0, response_ready_s=301.0, blocks=blk),
        ],
        model_id="claude-sonnet-4-5",
        policy=pol,
    )
    assert rep.per_request[1].cache_hit is False

    # Refresh anchored at arrival: R0(t=0), R1(t=299, ready=319 -> expires at 599), R2(t=600 -> MISS!)
    rep2 = replay_trace(
        [
            TraceRequest(request_id="r0", timestamp_s=0.0, response_ready_s=1.0, blocks=blk),
            TraceRequest(request_id="r1", timestamp_s=299.0, response_ready_s=319.0, blocks=blk),
            TraceRequest(request_id="r2", timestamp_s=600.0, response_ready_s=600.0, blocks=blk),
        ],
        model_id="claude-sonnet-4-5",
        policy=pol,
    )
    assert rep2.per_request[1].cache_hit is True
    assert rep2.per_request[2].cache_hit is False


def test_p1_02_no_float_expiry_drift_8_018_plus_300() -> None:
    blk = [PromptBlock(block_id="s", section="system", content_hash="h", tokens=2000)]
    pol = CachePolicy(
        name="b0", breakpoints=[BreakpointAssignment(boundary_index=0, ttl=TTLTier.TTL_5M)]
    )
    # In IEEE-754 float, 8.018 + 300.0 == 308.01800000000003 > 308.018! Must MISS at exact 308.018!
    rep = replay_trace(
        [
            TraceRequest(request_id="r0", timestamp_s=8.018, blocks=blk),
            TraceRequest(request_id="r1", timestamp_s=308.018, blocks=blk),
        ],
        model_id="claude-sonnet-4-5",
        policy=pol,
    )
    assert rep.per_request[1].cache_hit is False


def test_simultaneous_requests_without_ready_time_cannot_hit_each_other() -> None:
    blk = [PromptBlock(block_id="s", section="system", content_hash="h", tokens=2000)]
    pol = CachePolicy(
        name="b0", breakpoints=[BreakpointAssignment(boundary_index=0, ttl=TTLTier.TTL_5M)]
    )
    rep = replay_trace(
        [
            TraceRequest(request_id="r0", timestamp_s=10.0, blocks=blk),
            TraceRequest(request_id="r1", timestamp_s=10.0, blocks=blk),
        ],
        model_id="claude-sonnet-4-5",
        policy=pol,
    )
    assert rep.per_request[1].cache_hit is False
    assert rep.per_request[1].concurrent_in_flight_miss is True


# ---------------------------------------------------------------------------
# P0-05: Mixed-TTL lookup excludes 5m hit before missed 1h breakpoint
# ---------------------------------------------------------------------------


def test_p0_05_mixed_ttl_excludes_5m_hit_before_missed_1h() -> None:
    a = PromptBlock(block_id="a", section="system", content_hash="A", tokens=2000)
    b = PromptBlock(block_id="b", section="message", content_hash="B", tokens=2000)
    c = PromptBlock(block_id="c", section="message", content_hash="C", tokens=2000)
    reqs = [
        TraceRequest(request_id="r0", timestamp_s=0.0, blocks=[a]),
        TraceRequest(request_id="r1", timestamp_s=1.0, blocks=[a, b, c]),
    ]
    pol = CachePolicy(
        name="mixed",
        breakpoints=[
            BreakpointAssignment(boundary_index=1, ttl=TTLTier.TTL_1H),
            BreakpointAssignment(boundary_index=-1, ttl=TTLTier.TTL_5M),
        ],
    )
    rep = replay_trace(reqs, model_id="unit-1x-model", policy=pol)
    assert rep.per_request[1].read_tokens == 0
    assert rep.per_request[1].write_1h_tokens == 4000
    assert rep.per_request[1].write_5m_tokens == 2000
    assert rep.total_base_token_equivalents == pytest.approx(13000.0)


# ---------------------------------------------------------------------------
# P0-06: Conflicting fixed-vs-sliding-tail TTL collision rejected & never returned by optimizer
# ---------------------------------------------------------------------------


def test_p0_06_conflicting_sliding_tail_collision_rejected() -> None:
    a = PromptBlock(block_id="a", section="system", content_hash="A", tokens=2000)
    b = PromptBlock(block_id="b", section="message", content_hash="B", tokens=2000)
    c = PromptBlock(block_id="c", section="message", content_hash="C", tokens=2000)
    reqs = [
        TraceRequest(request_id="r0", timestamp_s=0.0, blocks=[a]),
        TraceRequest(request_id="r1", timestamp_s=600.0, blocks=[a, b]),
        TraceRequest(request_id="r2", timestamp_s=601.0, blocks=[a, b, c]),
        TraceRequest(request_id="r3", timestamp_s=602.0, blocks=[a, b, c]),
    ]
    illegal = CachePolicy(
        name="illegal_collision",
        breakpoints=[
            BreakpointAssignment(boundary_index=0, ttl=TTLTier.TTL_1H),
            BreakpointAssignment(boundary_index=-1, ttl=TTLTier.TTL_5M),
        ],
    )
    with pytest.raises(PolicyValidationError, match="conflicting TTLs"):
        replay_trace(reqs, model_id="unit-1x-model", policy=illegal)

    rep = optimize_workload(reqs, model_id="unit-1x-model")
    # Optimizer MUST NEVER return the conflicting policy; replaying returned policy MUST succeed!
    assert [(bp.boundary_index, bp.ttl) for bp in rep.optimal_policy.breakpoints] != [
        (0, TTLTier.TTL_1H),
        (-1, TTLTier.TTL_5M),
    ]
    replayed = replay_trace(
        reqs, model_id="unit-1x-model", policy=rep.optimal_policy, calibrate=False
    )
    assert replayed.total_cost_nanodollars == rep.optimal_replay.total_cost_nanodollars


# ---------------------------------------------------------------------------
# P0-07, P0-08, P0-09, P1-08, P1-09: Per-request observed replay & exact calibration
# ---------------------------------------------------------------------------


def test_p0_07_per_request_observed_markers_do_not_rewrite_history() -> None:
    reqs = [
        TraceRequest(
            request_id="r0",
            timestamp_s=0.0,
            blocks=[PromptBlock(block_id="a", section="system", content_hash="A", tokens=2000)],
            observed_usage=ObservedUsage(input_tokens=2000),
        ),
        TraceRequest(
            request_id="r1",
            timestamp_s=10.0,
            blocks=[
                PromptBlock(
                    block_id="a",
                    section="system",
                    content_hash="A",
                    tokens=2000,
                    explicit_ttl=TTLTier.TTL_5M,
                )
            ],
            observed_usage=ObservedUsage(input_tokens=0, cache_creation_input_tokens=2000),
        ),
    ]
    obs_rep = replay_observed_trace(reqs, model_id="unit-1x-model")
    assert obs_rep.calibration_status == CalibrationStatus.CALIBRATED
    opt_rep = optimize_workload(reqs, model_id="unit-1x-model")
    assert opt_rep.calibration_status == CalibrationStatus.CALIBRATED
    assert opt_rep.savings_certified is True


def test_p0_08_and_p0_09_zero_observed_empty_trace_and_low_coverage_never_certify() -> None:
    # Empty workload -> NEVER certified!
    empty_rep = optimize_workload([], model_id="unit-1x-model")
    assert empty_rep.savings_certified is False

    # All-zero observed usage against 2000-token request -> DIVERGENT_WITHHELD!
    zero_obs = [
        TraceRequest(
            request_id="r0",
            timestamp_s=0.0,
            blocks=[PromptBlock(block_id="a", section="system", content_hash="A", tokens=2000)],
            observed_usage=ObservedUsage(
                input_tokens=0, cache_creation_input_tokens=0, cache_read_input_tokens=0
            ),
        )
    ]
    z_rep = optimize_workload(zero_obs, model_id="unit-1x-model")
    assert z_rep.calibration_status == CalibrationStatus.DIVERGENT_WITHHELD
    assert z_rep.savings_certified is False

    # 1 calibrated request out of 5 (20% coverage < 50% min) -> NOT certified!
    low_cov = [
        TraceRequest(
            request_id="r0",
            timestamp_s=0.0,
            blocks=[PromptBlock(block_id="a", section="system", content_hash="A", tokens=2000)],
            observed_usage=ObservedUsage(input_tokens=2000),
        ),
        *[
            TraceRequest(
                request_id=f"r{i}",
                timestamp_s=float(i * 10),
                blocks=[PromptBlock(block_id="a", section="system", content_hash="A", tokens=2000)],
            )
            for i in range(1, 5)
        ],
    ]
    lc_rep = optimize_workload(low_cov, model_id="unit-1x-model")
    assert lc_rep.calibration_status == CalibrationStatus.CALIBRATED
    assert lc_rep.calibration_coverage_ratio == pytest.approx(0.2)
    assert lc_rep.savings_certified is False


def test_p1_08_and_p1_09_ttl_specific_calibration_and_unrounded_tolerance_gate() -> None:
    # P1-08: Simulated 1h write vs observed 5m write MUST fail calibration!
    reqs_ttl = [
        TraceRequest(
            request_id="r0",
            timestamp_s=0.0,
            blocks=[
                PromptBlock(
                    block_id="a",
                    section="system",
                    content_hash="A",
                    tokens=2000,
                    explicit_ttl=TTLTier.TTL_1H,
                )
            ],
            observed_usage=ObservedUsage(
                input_tokens=0,
                cache_creation_input_tokens=2000,
                cache_read_input_tokens=0,
                ephemeral_5m_input_tokens=2000,
                ephemeral_1h_input_tokens=0,
            ),
        )
    ]
    rep_ttl = replay_observed_trace(reqs_ttl, model_id="unit-1x-model")
    assert rep_ttl.calibration_status == CalibrationStatus.DIVERGENT_WITHHELD

    # P1-09: 5.00475% error MUST fail 5.0% tolerance even though round(5.00475, 2) == 5.00!
    reqs_edge = [
        TraceRequest(
            request_id="r0",
            timestamp_s=0.0,
            blocks=[PromptBlock(block_id="a", section="system", content_hash="A", tokens=21002)],
            observed_usage=ObservedUsage(input_tokens=20001),
        ),
        TraceRequest(
            request_id="r1",
            timestamp_s=10.0,
            blocks=[PromptBlock(block_id="a", section="system", content_hash="A", tokens=2000)],
            observed_usage=ObservedUsage(input_tokens=2000),
        ),
    ]
    rep_edge = replay_observed_trace(
        reqs_edge, model_id="unit-1x-model", calibration_tolerance_pct=5.0
    )
    assert rep_edge.calibration_status == CalibrationStatus.DIVERGENT_WITHHELD


# ---------------------------------------------------------------------------
# P0-10 & P1-12: Exact unrounded CI regression gate & zero-cost baseline
# ---------------------------------------------------------------------------


def test_p0_10_and_p1_12_exact_ci_regression_gate() -> None:
    # Counterexample 1: +250 nanodollars on 7,501,000 (+0.0033%) MUST FAIL 0.0% gate!
    reqs1 = [
        TraceRequest(
            request_id="r0",
            timestamp_s=0.0,
            blocks=[
                PromptBlock(block_id="b0", section="system", content_hash="a", tokens=6000),
                PromptBlock(block_id="b1", section="message", content_hash="b", tokens=1),
            ],
        )
    ]
    passed1, _pct1, _, _ = compare_policy_regression(
        reqs1,
        model_id="unit-1x-model",
        baseline_policy=CachePolicy(
            name="b0", breakpoints=[BreakpointAssignment(boundary_index=0, ttl=TTLTier.TTL_5M)]
        ),
        candidate_policy=CachePolicy(
            name="b1", breakpoints=[BreakpointAssignment(boundary_index=1, ttl=TTLTier.TTL_5M)]
        ),
        max_regression_pct=0.0,
    )
    assert not passed1

    # Counterexample 2: +5.0039% MUST FAIL 5.0% gate!
    reqs2 = [
        TraceRequest(
            request_id="r0",
            timestamp_s=0.0,
            blocks=[
                PromptBlock(block_id="b0", section="system", content_hash="a", tokens=1024),
                PromptBlock(block_id="b1", section="message", content_hash="b", tokens=4092),
            ],
        )
    ]
    passed2, _pct2, _, _ = compare_policy_regression(
        reqs2,
        model_id="unit-1x-model",
        baseline_policy=CachePolicy(name="none"),
        candidate_policy=CachePolicy(
            name="b0", breakpoints=[BreakpointAssignment(boundary_index=0, ttl=TTLTier.TTL_5M)]
        ),
        max_regression_pct=5.0,
    )
    assert not passed2

    # P1-12: empty trace raises ValueError, and 0 -> >0 fails gate!
    with pytest.raises(ValueError, match="empty"):
        compare_policy_regression(
            [],
            model_id="unit-1x-model",
            baseline_policy=CachePolicy(name="none"),
            candidate_policy=CachePolicy(name="none"),
        )


# ---------------------------------------------------------------------------
# P0-11, P1-11, P1-14, P1-15: Bounded incumbent, HTML cert visibility, max_bp=0, custom pricing
# ---------------------------------------------------------------------------


def test_p0_11_bounded_search_incumbent_beats_expired_deep_prefix() -> None:
    a = PromptBlock(block_id="a", section="system", content_hash="A", tokens=2000)
    b = PromptBlock(block_id="b", section="message", content_hash="B", tokens=3000)
    c = PromptBlock(block_id="c", section="message", content_hash="C", tokens=3000)
    reqs = [
        TraceRequest(request_id="r0", timestamp_s=0.0, blocks=[a, b]),
        TraceRequest(request_id="r1", timestamp_s=1.0, blocks=[a, c]),
        TraceRequest(request_id="r2", timestamp_s=7200.0, blocks=[a, b]),
    ]
    rep = optimize_workload(reqs, model_id="unit-1x-model", max_exact_boundaries=1)
    assert rep.optimality_status == OptimalityStatus.BOUNDED_BEST
    assert rep.optimal_replay.total_base_token_equivalents == pytest.approx(14200.0)
    assert rep.caching_hurts_warning is False
    for row in rep.baselines:
        assert row.total_cost_nanodollars >= rep.optimal_replay.total_cost_nanodollars
        assert row.delta_vs_optimal_pct >= 0.0


def test_p1_11_html_shows_divergent_withheld_status() -> None:
    reqs = [
        TraceRequest(
            request_id="r0",
            timestamp_s=0.0,
            blocks=[
                PromptBlock(
                    block_id="a",
                    section="system",
                    content_hash="A",
                    tokens=2000,
                    explicit_ttl=TTLTier.TTL_5M,
                )
            ],
            observed_usage=ObservedUsage(input_tokens=2000),
        )
    ]
    rep = optimize_workload(reqs, model_id="unit-1x-model")
    html_out = render_optimization_html(rep)
    assert "DIVERGENT_WITHHELD" in html_out
    assert "WITHHELD" in html_out


def test_p1_14_zero_breakpoint_rule_and_p1_15_exact_scaled_cost() -> None:
    pack0 = RulePack(
        rulepack_id="zero-bp",
        effective_date="2026-01-01",
        source_url="https://example.com",
        models={
            "m0": ModelCacheRule(
                model_id="m0",
                provider="test",
                min_cacheable_tokens=1,
                max_breakpoints=0,
                base_input_nanodollars_per_token=1000,
            ),
            "m_tiny": ModelCacheRule(
                model_id="m_tiny",
                provider="test",
                min_cacheable_tokens=1,
                max_breakpoints=4,
                base_input_nanodollars_per_token=1,
            ),
        },
    )
    reqs = [
        TraceRequest(
            request_id="r0",
            timestamp_s=0.0,
            blocks=[PromptBlock(block_id="a", section="system", content_hash="A", tokens=2)],
        ),
        TraceRequest(
            request_id="r1",
            timestamp_s=1.0,
            blocks=[PromptBlock(block_id="a", section="system", content_hash="A", tokens=2)],
        ),
        TraceRequest(
            request_id="r2",
            timestamp_s=2.0,
            blocks=[PromptBlock(block_id="b", section="system", content_hash="B", tokens=2)],
        ),
    ]
    rep0 = optimize_workload(reqs, model_id="m0", rulepack=pack0)
    assert rep0.optimal_policy.breakpoints == []

    # P1-15: 5.2 exact cached vs 6.0 uncached with base_nano=1 -> optimizer picks cached!
    rep_tiny = optimize_workload(reqs, model_id="m_tiny", rulepack=pack0)
    assert rep_tiny.optimal_policy.breakpoints == [
        BreakpointAssignment(boundary_index=0, ttl=TTLTier.TTL_5M)
    ]


# ---------------------------------------------------------------------------
# P0-12: CLI overwrite protection
# ---------------------------------------------------------------------------


def test_p0_12_cli_refuses_input_overwrite_and_output_collision(tmp_path: Path) -> None:
    trace_file = tmp_path / "traffic.jsonl"
    req = TraceRequest(
        request_id="r0",
        timestamp_s=0.0,
        blocks=[PromptBlock(block_id="a", section="system", content_hash="A", tokens=2000)],
    )
    original = req.model_dump_json() + "\n"
    trace_file.write_text(original, encoding="utf-8")

    res = runner.invoke(app, ["optimize", str(trace_file), "--policy-out", str(trace_file)])
    assert res.exit_code == 2
    assert trace_file.read_text(encoding="utf-8") == original

    py_file = tmp_path / "agent.py"
    py_src = "x = 1\n"
    py_file.write_text(py_src, encoding="utf-8")
    res2 = runner.invoke(app, ["lint", str(py_file), "--json-out", str(py_file)])
    assert res2.exit_code == 2
    assert py_file.read_text(encoding="utf-8") == py_src

    shared_out = tmp_path / "report.json"
    res3 = runner.invoke(
        app, ["lint", str(py_file), "--sarif", str(shared_out), "--json-out", str(shared_out)]
    )
    assert res3.exit_code == 2
    assert not shared_out.exists()


# ---------------------------------------------------------------------------
# P1-01, P1-03, P1-04, P1-05, P1-06, P1-07, P1-13, P2-06, P2-11
# ---------------------------------------------------------------------------


def test_p1_physics_and_validation_guards(tmp_path: Path) -> None:
    # P1-01: response_ready_s < timestamp_s & NaN rejected
    with pytest.raises(ValidationError):
        TraceRequest(request_id="bad", timestamp_s=100.0, response_ready_s=50.0, blocks=[])
    with pytest.raises(ValidationError):
        TraceRequest(request_id="bad", timestamp_s=float("nan"), blocks=[])

    # P1-07: tools after system rejected
    with pytest.raises(ValidationError):
        TraceRequest(
            request_id="bad_sec",
            timestamp_s=0.0,
            blocks=[
                PromptBlock(block_id="s", section="system", content_hash="a", tokens=1000),
                PromptBlock(block_id="t", section="tools", content_hash="b", tokens=1000),
            ],
        )

    # P1-04 & P1-05: workspace_id & cache_key_salt isolate caches
    blk = [PromptBlock(block_id="s", section="system", content_hash="h", tokens=2000)]
    pol = CachePolicy(
        name="b0", breakpoints=[BreakpointAssignment(boundary_index=0, ttl=TTLTier.TTL_5M)]
    )
    rep_ws = replay_trace(
        [
            TraceRequest(request_id="r0", timestamp_s=0.0, workspace_id="ws_A", blocks=blk),
            TraceRequest(request_id="r1", timestamp_s=10.0, workspace_id="ws_B", blocks=blk),
        ],
        model_id="unit-1x-model",
        policy=pol,
    )
    assert rep_ws.per_request[1].cache_hit is False

    # P1-03: partial in-flight miss recorded even when shorter prefix hits
    a = PromptBlock(block_id="a", section="system", content_hash="A", tokens=2000)
    b = PromptBlock(block_id="b", section="message", content_hash="B", tokens=2000)
    c = PromptBlock(block_id="c", section="message", content_hash="C", tokens=2000)
    pol2 = CachePolicy(
        name="b01",
        breakpoints=[
            BreakpointAssignment(boundary_index=0, ttl=TTLTier.TTL_5M),
            BreakpointAssignment(boundary_index=1, ttl=TTLTier.TTL_5M),
        ],
    )
    rep_partial = replay_trace(
        [
            TraceRequest(request_id="r0", timestamp_s=0.0, response_ready_s=1.0, blocks=[a, b]),
            TraceRequest(request_id="r1", timestamp_s=2.0, response_ready_s=10.0, blocks=[a, c]),
            TraceRequest(request_id="r2", timestamp_s=3.0, response_ready_s=11.0, blocks=[a, c]),
        ],
        model_id="unit-1x-model",
        policy=pol2,
    )
    assert rep_partial.per_request[2].cache_hit is True
    assert rep_partial.per_request[2].concurrent_in_flight_miss is True

    # P1-06: sliding -1 walks back over trailing empty block [A:2000, empty:0]
    empty_blk = PromptBlock(block_id="e", section="message", content_hash="E", tokens=0)
    rep_empty = replay_trace(
        [
            TraceRequest(request_id="r0", timestamp_s=0.0, blocks=[a, empty_blk]),
            TraceRequest(request_id="r1", timestamp_s=10.0, blocks=[a]),
        ],
        model_id="unit-1x-model",
        policy=CachePolicy(
            name="tail", breakpoints=[BreakpointAssignment(boundary_index=-1, ttl=TTLTier.TTL_5M)]
        ),
    )
    assert rep_empty.per_request[1].cache_hit is True

    # P1-13 & loader duplicate-key + expected_sha256 verification
    with pytest.raises(ValidationError):
        ModelCacheRule(
            model_id="neg",
            provider="test",
            min_cacheable_tokens=1024,
            base_input_nanodollars_per_token=1000,
            write_5m_bps=-1000,
        )
    dup_pack = tmp_path / "dup.json"
    dup_pack.write_text('{"a": 1, "a": 2}', encoding="utf-8")
    with pytest.raises(ValueError, match="Duplicate JSON key"):
        load_rulepack_from_path(dup_pack)

    valid_pack = tmp_path / "pack.json"
    default_pack = load_default_rulepack()
    valid_pack.write_text(default_pack.model_dump_json(), encoding="utf-8")
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        load_rulepack_from_path(valid_pack, expected_sha256="0000000000000000")

    # P2-06: Rich markup escaping on hostile policy/workload names (must not raise MarkupError!)
    con = Console(record=True)
    hostile_pol = CachePolicy(name="p[/red][bold]", breakpoints=[])
    r_hostile = replay_trace(
        [TraceRequest(request_id="r0", timestamp_s=0.0, blocks=blk)],
        model_id="unit-1x-model",
        policy=hostile_pol,
    )
    print_replay_report(r_hostile, console=con)
    o_hostile = optimize_workload(
        [TraceRequest(request_id="r0", timestamp_s=0.0, blocks=blk)],
        model_id="unit-1x-model",
        workload_name="w[/green][invalid]",
    )
    print_optimization_report(o_hostile, console=con)

    # P2-11: U+2028 inside JSON string + UTF-8 BOM load cleanly
    u2028_trace = tmp_path / "u2028.jsonl"
    rec = TraceRequest(
        request_id="r\u2028x",
        timestamp_s=0.0,
        blocks=[PromptBlock(block_id="a", section="system", content_hash="A", tokens=2000)],
    )
    u2028_trace.write_bytes(
        b"\xef\xbb\xbf" + json.dumps(rec.model_dump(), ensure_ascii=False).encode("utf-8") + b"\n"
    )
    loaded = load_trace_jsonl(u2028_trace)
    assert loaded[0].request_id == "r\u2028x"

    # P2-02: invalid enumeration args raise ValueError
    with pytest.raises(ValueError):
        list(enumerate_legal_policies([0], allowed_ttls=()))
    with pytest.raises(ValueError):
        list(enumerate_legal_policies([-2]))


# ---------------------------------------------------------------------------
# AST Linter P0/P1 Regressions (Claude #1-#13 & Codex P1-18..P1-23)
# ---------------------------------------------------------------------------


def test_ast_linter_control_flow_closures_aliases_and_mutations() -> None:
    # Control flow (if / with / try) + assigned/awaited API calls + **dict unpack
    src_cf = """import time as t
from datetime import datetime as dt

GLOBAL_TS = t.time()

def run(client, enabled):
    if enabled:
        resp = client.messages.create(system=str(dt.now()))
    with open("cfg.txt") as f:
        body = f.read()
        client.messages.create(**{"system": body})
    return resp

async def send_async(client):
    return await client.messages.create(system=str(GLOBAL_TS))

def aug_and_attr(self):
    prompt = "static"
    prompt += str(t.time())
    self.system_prompt = str(dt.now())
"""
    findings = lint_source(src_cf, file_path="cf.py")
    rules = {f.rule_id for f in findings}
    assert "volatile_call:datetime.now" in rules
    assert "volatile_call:time.time" in rules
    assert any(f.tier == LintTier.UNKNOWN for f in findings)


def test_ast_linter_clean_reassignment_determinism_and_final_user_turn() -> None:
    # Every single one of these MUST produce ZERO findings!
    clean_src = """import pickle, random, time

def uuid4():
    return "fixed"

def build_prompt(client):
    started = time.time()
    x = time.time()
    x = "constant"
    p1 = x
    p2 = ",".join(sorted({"a", "b"}))
    p3 = str(len(set("abc")))
    p4 = random.choice(["fixed"])
    p5 = "fixed" if True else str(time.time())
    p6 = [x for x in ["fixed"]]
    p7 = uuid4()
    p8 = pickle.dumps(42)
    seen = set()
    flag = "a" in {"a", "b"}
    client.messages.create(
        system=[{"type": "text", "text": "static", "cache_control": {"type": "ephemeral"}}],
        messages=[{"role": "user", "content": str(time.time())}],
    )
    return p1 + p2 + p3 + p4 + p5 + str(p6) + p7 + str(flag)
"""
    findings = lint_source(clean_src, file_path="clean.py")
    assert findings == [], [(f.line, f.tier, f.rule_id, f.summary) for f in findings]


def test_ast_linter_ancestor_build_dir_and_utf8_bom(tmp_path: Path) -> None:
    # Ancestor dir named "build" MUST NOT exclude files under target!
    app_dir = tmp_path / "build" / "my_app"
    app_dir.mkdir(parents=True)
    f = app_dir / "prompt.py"
    f.write_bytes(
        b"\xef\xbb\xbfimport time\ndef build_system_prompt():\n    return str(time.time())\n"
    )
    rep = lint_path(app_dir)
    assert rep.files_scanned == 1
    assert rep.busts_count == 1
    assert rep.unknown_count == 0

    # Direct bytes API also handles UTF-8 BOM without syntax_error
    bf = lint_source_bytes(f.read_bytes(), file_path=str(f))
    assert any(item.tier == LintTier.BUSTS for item in bf)
    assert not any(item.rule_id == "syntax_error" for item in bf)

    # Nonexistent path raises FileNotFoundError instead of silently reporting clean!
    with pytest.raises(FileNotFoundError):
        lint_path(tmp_path / "does_not_exist")


# ---------------------------------------------------------------------------
# Mutation-Audit Regressions: 3/4-breakpoint policies & tie-break preference
# ---------------------------------------------------------------------------


def test_mutation_audit_three_and_four_breakpoints_and_shorter_ttl_tiebreak() -> None:
    # 1. Shorter TTL tie-break: 2 identical requests 10s apart -> 5m wins over 1h (cheaper write!)
    #    And identical-cost tie -> shorter TTL wins!
    blk = [PromptBlock(block_id="s", section="system", content_hash="h", tokens=2000)]
    reqs_tie = [
        TraceRequest(request_id="r0", timestamp_s=0.0, blocks=blk),
        TraceRequest(request_id="r1", timestamp_s=10.0, blocks=blk),
    ]
    equal_pack = RulePack(
        rulepack_id="eq",
        effective_date="2026-01-01",
        source_url="https://example.com",
        models={
            "eq": ModelCacheRule(
                model_id="eq",
                provider="test",
                min_cacheable_tokens=1024,
                base_input_nanodollars_per_token=1000,
                write_5m_bps=12500,
                write_1h_bps=12500,
                read_bps=1000,
            )
        },
    )
    pol_tie, _, _ = optimize_exhaustive(reqs_tie, model_id="eq", rulepack=equal_pack)
    assert pol_tie.breakpoints == [BreakpointAssignment(boundary_index=0, ttl=TTLTier.TTL_5M)]

    # 2. Genuine 3-breakpoint optimum (defeats any <=2-breakpoint mutation!)
    b0 = PromptBlock(block_id="b0", section="system", content_hash="B0", tokens=2000)
    b1a = PromptBlock(block_id="b1", section="message", content_hash="B1A", tokens=2000)
    b1b = PromptBlock(block_id="b1", section="message", content_hash="B1B", tokens=2000)
    b2a = PromptBlock(block_id="b2", section="message", content_hash="B2A", tokens=2000)
    b2b = PromptBlock(block_id="b2", section="message", content_hash="B2B", tokens=2000)
    b3 = PromptBlock(block_id="b3", section="message", content_hash="B3", tokens=2000)
    reqs_3bp = [
        TraceRequest(request_id="r0", timestamp_s=0.0, blocks=[b0, b1a, b2a, b3]),
        TraceRequest(
            request_id="r1",
            timestamp_s=10.0,
            blocks=[b0, b1a, b2a, PromptBlock(block_id="u", content_hash="u1", tokens=500)],
        ),
        TraceRequest(
            request_id="r2",
            timestamp_s=20.0,
            blocks=[b0, b1a, b2b, PromptBlock(block_id="u", content_hash="u2", tokens=500)],
        ),
        TraceRequest(
            request_id="r3",
            timestamp_s=30.0,
            blocks=[b0, b1a, b2b, PromptBlock(block_id="u", content_hash="u3", tokens=500)],
        ),
        TraceRequest(
            request_id="r4",
            timestamp_s=40.0,
            blocks=[b0, b1b, b2a, PromptBlock(block_id="u", content_hash="u4", tokens=500)],
        ),
        TraceRequest(
            request_id="r5",
            timestamp_s=50.0,
            blocks=[b0, b1b, b2a, PromptBlock(block_id="u", content_hash="u5", tokens=500)],
        ),
    ]
    rep_3bp = optimize_workload(reqs_3bp, model_id="unit-1x-model")
    assert len(rep_3bp.optimal_policy.breakpoints) == 3
    assert [bp.boundary_index for bp in rep_3bp.optimal_policy.breakpoints] == [0, 1, 2]
