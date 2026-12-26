"""Core tests and independent Hypothesis proofs for CacheToll replay engine and mixed-TTL optimizer."""

from __future__ import annotations

import itertools
import json
from pathlib import Path

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from cachetoll.bench.suite import build_mixed_ttl_workload
from cachetoll.models import (
    BreakpointAssignment,
    CachePolicy,
    CalibrationStatus,
    ObservedUsage,
    OptimalityStatus,
    PromptBlock,
    TraceRequest,
    TTLTier,
)
from cachetoll.opt.optimizer import (
    _fast_replay_cost,
    _is_policy_legal_for_pre,
    _precompute_requests,
    compare_policy_regression,
    optimize_exhaustive,
    optimize_workload,
)
from cachetoll.rules.loader import UnsupportedModelError, get_model_rule, load_default_rulepack
from cachetoll.sim.replay import (
    PolicyValidationError,
    load_trace_jsonl,
    nanodollars_to_usd_str,
    replay_trace,
    validate_policy,
)


def test_spaced_mixed_ttl_exact_math() -> None:
    """Reproduces exact 58,400 vs 70,800 base-token equivalents (17.51% savings vs best uniform)."""
    reqs = build_mixed_ttl_workload(timestamps_s=[0, 60, 600, 660, 1200, 1260])
    rep = optimize_workload(reqs, model_id="unit-1x-model", workload_name="spaced_6req")

    assert rep.optimality_status == OptimalityStatus.EXACT_OPTIMAL
    assert rep.optimal_replay.total_base_token_equivalents == pytest.approx(58400.0)
    assert rep.optimal_replay.total_cost_nanodollars == 58_400_000
    assert rep.optimal_replay.total_cost_usd == "0.058400"
    assert [(b.boundary_index, b.ttl) for b in rep.optimal_policy.breakpoints] == [
        (0, TTLTier.TTL_1H),
        (1, TTLTier.TTL_5M),
    ]
    by_name = {b.strategy_name: b for b in rep.baselines}
    assert by_name["best_uniform_5m"].total_base_token_equivalents == pytest.approx(70800.0)
    assert by_name["best_uniform_1h"].total_base_token_equivalents == pytest.approx(74000.0)
    assert rep.savings_vs_best_uniform_pct == pytest.approx(17.51, abs=0.05)


def test_bursty_30s_mixed_ttl_regression() -> None:
    """Same mixed 1h+5m policy costs +11.45% MORE than uniform 5m on 30s burst cadence."""
    reqs = build_mixed_ttl_workload(timestamps_s=[0, 30, 60, 90, 120, 150])
    rep = optimize_workload(reqs, model_id="unit-1x-model", workload_name="bursty_30s")

    assert rep.optimal_replay.total_base_token_equivalents == pytest.approx(52400.0)
    assert [(b.boundary_index, b.ttl) for b in rep.optimal_policy.breakpoints] == [
        (0, TTLTier.TTL_5M),
        (1, TTLTier.TTL_5M),
    ]
    mixed = CachePolicy(
        name="mixed",
        breakpoints=[
            BreakpointAssignment(boundary_index=0, ttl=TTLTier.TTL_1H),
            BreakpointAssignment(boundary_index=1, ttl=TTLTier.TTL_5M),
        ],
    )
    passed, reg_pct, base_rep, cand_rep = compare_policy_regression(
        reqs,
        model_id="unit-1x-model",
        baseline_policy=rep.optimal_policy,
        candidate_policy=mixed,
        max_regression_pct=5.0,
    )
    assert not passed
    assert base_rep.total_base_token_equivalents == pytest.approx(52400.0)
    assert cand_rep.total_base_token_equivalents == pytest.approx(58400.0)
    assert reg_pct == pytest.approx(11.45, abs=0.05)


@pytest.mark.parametrize(
    ("extra_blocks", "expect_hit"),
    [(19, True), (20, False), (21, False)],
)
def test_exact_lookback_window_19_20_21(extra_blocks: int, expect_hit: bool) -> None:
    """Anthropic 20-block inclusive lookback window: distance 19 HITS, distance 20 & 21 MISS."""
    base = [PromptBlock(block_id="sys", section="system", content_hash="root", tokens=2000)]
    tail = [
        PromptBlock(block_id=f"m{i}", section="message", content_hash=f"msg_{i}", tokens=100)
        for i in range(extra_blocks)
    ]
    reqs = [
        TraceRequest(request_id="r0", timestamp_s=0.0, blocks=base),
        TraceRequest(request_id="r1", timestamp_s=15.0, blocks=base + tail),
    ]
    pol = CachePolicy(
        name="auto_tail_5m",
        breakpoints=[BreakpointAssignment(boundary_index=-1, ttl=TTLTier.TTL_5M)],
    )
    rep = replay_trace(reqs, model_id="claude-sonnet-4-5", policy=pol)
    assert rep.per_request[1].cache_hit is expect_hit
    assert rep.per_request[1].read_tokens == (2000 if expect_hit else 0)


def test_genuine_sliding_tail_beats_all_fixed_policies() -> None:
    """Growing 6-turn conversation (>4 turns!) proves sliding-tail (-1) beats every fixed <=4-bp policy."""
    turns = [
        PromptBlock(block_id=f"t{i}", section="message", content_hash=f"turn_{i}", tokens=2000)
        for i in range(7)
    ]
    reqs = [
        TraceRequest(request_id=f"r{k}", timestamp_s=float(k * 10), blocks=turns[: k + 1])
        for k in range(7)
    ]
    rep = optimize_workload(reqs, model_id="unit-1x-model", workload_name="growing_7turn")
    assert rep.optimality_status == OptimalityStatus.EXACT_OPTIMAL
    assert any(bp.boundary_index == -1 for bp in rep.optimal_policy.breakpoints)
    # Must strictly beat best fixed-only policy (since 7 turns exceed 4 static breakpoints!)
    fixed_only, fixed_cost, _ = optimize_exhaustive(
        reqs, model_id="unit-1x-model", candidate_indices=list(range(7))
    )
    assert rep.optimal_replay.total_cost_nanodollars < fixed_cost
    assert fixed_only.breakpoints


def test_policy_validation_rejects_all_illegal_configurations() -> None:
    _, rule = get_model_rule("claude-sonnet-4-5")

    with pytest.raises(PolicyValidationError, match="exceeding"):
        validate_policy(
            CachePolicy(
                name="five",
                breakpoints=[
                    BreakpointAssignment(boundary_index=i, ttl=TTLTier.TTL_5M) for i in range(5)
                ],
            ),
            rule,
        )

    with pytest.raises(PolicyValidationError, match="monotonic"):
        validate_policy(
            CachePolicy(
                name="nonmono",
                breakpoints=[
                    BreakpointAssignment(boundary_index=0, ttl=TTLTier.TTL_5M),
                    BreakpointAssignment(boundary_index=1, ttl=TTLTier.TTL_1H),
                ],
            ),
            rule,
        )

    with pytest.raises(PolicyValidationError, match="after last-block"):
        validate_policy(
            CachePolicy(
                name="after_last",
                breakpoints=[
                    BreakpointAssignment(boundary_index=-1, ttl=TTLTier.TTL_1H),
                    BreakpointAssignment(boundary_index=0, ttl=TTLTier.TTL_5M),
                ],
            ),
            rule,
        )

    with pytest.raises(PolicyValidationError, match="duplicate"):
        validate_policy(
            CachePolicy(
                name="dup_last",
                breakpoints=[
                    BreakpointAssignment(boundary_index=-1, ttl=TTLTier.TTL_5M),
                    BreakpointAssignment(boundary_index=-1, ttl=TTLTier.TTL_5M),
                ],
            ),
            rule,
        )

    with pytest.raises(PolicyValidationError, match="strictly increasing"):
        validate_policy(
            CachePolicy(
                name="noninc",
                breakpoints=[
                    BreakpointAssignment(boundary_index=2, ttl=TTLTier.TTL_5M),
                    BreakpointAssignment(boundary_index=1, ttl=TTLTier.TTL_5M),
                ],
            ),
            rule,
        )


def test_unknown_model_and_rulepack_hash() -> None:
    pack = load_default_rulepack()
    assert len(pack.sha256) == 16
    with pytest.raises(UnsupportedModelError) as exc_info:
        get_model_rule("nonexistent-model-xyz")
    assert not str(exc_info.value).startswith("'")


def test_calibration_states_and_strict_certification() -> None:
    base_reqs = [
        TraceRequest(
            request_id="r0",
            timestamp_s=0.0,
            blocks=[
                PromptBlock(
                    block_id="sys",
                    section="system",
                    content_hash="h",
                    tokens=2000,
                    explicit_ttl=TTLTier.TTL_5M,
                ),
                PromptBlock(block_id="u", section="message", content_hash="u0", tokens=500),
            ],
        )
    ]
    # No observed usage -> UNVERIFIED_NO_USAGE and NEVER certified!
    r_unv = optimize_workload(base_reqs, model_id="claude-sonnet-4-5")
    assert r_unv.calibration_status == CalibrationStatus.UNVERIFIED_NO_USAGE
    assert r_unv.savings_certified is False
    assert r_unv.optimal_replay.calibration_status == CalibrationStatus.COUNTERFACTUAL

    # Matching usage -> CALIBRATED & certified!
    cal_reqs = [
        base_reqs[0].model_copy(
            update={
                "observed_usage": ObservedUsage(
                    input_tokens=500, cache_creation_input_tokens=2000, cache_read_input_tokens=0
                )
            }
        )
    ]
    r_cal = optimize_workload(cal_reqs, model_id="claude-sonnet-4-5")
    assert r_cal.calibration_status == CalibrationStatus.CALIBRATED
    assert r_cal.savings_certified is True
    assert r_cal.optimal_replay.calibration_status == CalibrationStatus.COUNTERFACTUAL

    # Divergent usage -> DIVERGENT_WITHHELD & savings_certified == False!
    div_reqs = [
        base_reqs[0].model_copy(
            update={
                "observed_usage": ObservedUsage(
                    input_tokens=2500, cache_creation_input_tokens=0, cache_read_input_tokens=0
                )
            }
        )
    ]
    r_div = optimize_workload(div_reqs, model_id="claude-sonnet-4-5")
    assert r_div.calibration_status == CalibrationStatus.DIVERGENT_WITHHELD
    assert r_div.savings_certified is False


def test_bounded_best_incumbent_beats_or_ties_all_baselines() -> None:
    """In BOUNDED_BEST mode, selected policy is NEVER worse than any evaluated legal baseline."""
    blocks = [
        PromptBlock(block_id=f"b{i}", section="message", content_hash=f"h{i}", tokens=1200)
        for i in range(10)
    ]
    reqs = [
        TraceRequest(request_id="r0", timestamp_s=0.0, blocks=blocks),
        TraceRequest(request_id="r1", timestamp_s=20.0, blocks=blocks),
    ]
    rep = optimize_workload(reqs, model_id="claude-sonnet-4-5", max_exact_boundaries=4)
    assert rep.optimality_status == OptimalityStatus.BOUNDED_BEST
    assert rep.savings_certified is False
    for b in rep.baselines:
        assert rep.optimal_replay.total_cost_nanodollars <= b.total_cost_nanodollars
        assert b.delta_vs_optimal_pct >= 0.0


def test_nanodollars_lossless_formatting_and_jsonl_loading(tmp_path: Path) -> None:
    assert nanodollars_to_usd_str(0) == "0.000000"
    assert nanodollars_to_usd_str(1) == "0.000000001"
    assert nanodollars_to_usd_str(499) == "0.000000499"
    assert nanodollars_to_usd_str(500) == "0.0000005"
    assert nanodollars_to_usd_str(1_281_250) == "0.00128125"
    assert nanodollars_to_usd_str(1_234_567_000) == "1.234567"

    trace = tmp_path / "sample.jsonl"
    reqs = build_mixed_ttl_workload(timestamps_s=[0, 60, 600, 660, 1200, 1260])
    trace.write_text("\n".join(r.model_dump_json() for r in reqs) + "\n", encoding="utf-8")
    loaded = load_trace_jsonl(trace)
    assert len(loaded) == 6
    assert loaded[0].blocks[0].tokens == 8000

    bad = tmp_path / "bad.jsonl"
    bad.write_text(json.dumps({"request_id": "x"}) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="Invalid trace record"):
        load_trace_jsonl(bad)


# ---------------------------------------------------------------------------
# Independent Cartesian-Product Reference Proof via Hypothesis (up to ALL 4 breakpoints!)
# ---------------------------------------------------------------------------


@st.composite
def _trace_strategy(draw: st.DrawFn) -> list[TraceRequest]:
    n_reqs = draw(st.integers(min_value=2, max_value=5))
    reqs: list[TraceRequest] = []
    t = 0.0
    for i in range(n_reqs):
        t += draw(st.sampled_from([0.0, 2.0, 30.0, 299.0, 300.0, 600.0, 3600.0]))
        latency = draw(st.sampled_from([0.0, 3.0, 10.0]))
        n_blocks = draw(st.integers(min_value=1, max_value=4))
        # Monotonic sections: tools -> system -> message
        sec_ranks = sorted(draw(st.lists(st.integers(0, 2), min_size=n_blocks, max_size=n_blocks)))
        sec_names = ["tools", "system", "message"]
        blks = [
            PromptBlock(
                block_id=f"b{j}",
                section=sec_names[sec_ranks[j]],
                content_hash=draw(st.sampled_from(["h0", "h1", "h2"])),
                tokens=draw(st.sampled_from([400, 1024, 1500, 3000])),
            )
            for j in range(n_blocks)
        ]
        reqs.append(
            TraceRequest(
                request_id=f"r{i}",
                timestamp_s=t,
                response_ready_s=t + latency,
                blocks=blks,
            )
        )
    return reqs


def _independent_all_legal_policies(
    candidates: list[int], max_bp: int = 4
) -> list[tuple[tuple[int, TTLTier], ...]]:
    """Independent Cartesian-product enumerator (NOT sharing optimizer's enumerator!)."""
    out: list[tuple[tuple[int, TTLTier], ...]] = []
    tiers = (TTLTier.NONE, TTLTier.TTL_1H, TTLTier.TTL_5M)
    for assign in itertools.product(tiers, repeat=len(candidates)):
        active = tuple((c, t) for c, t in zip(candidates, assign, strict=True) if t != TTLTier.NONE)
        if len(active) > max_bp:
            continue
        saw_5m = False
        valid = True
        for _, t in active:
            if t == TTLTier.TTL_5M:
                saw_5m = True
            elif t == TTLTier.TTL_1H and saw_5m:
                valid = False
                break
        if valid:
            out.append(active)
    return out


@given(reqs=_trace_strategy())
@settings(max_examples=25, deadline=None)
def test_hypothesis_independent_cartesian_global_optimality_all_4_breakpoints(
    reqs: list[TraceRequest],
) -> None:
    """Independent property proof over ALL <=4-breakpoint legal policies (including -1 sliding tail):
    1. ``_fast_replay_cost`` is BIT-IDENTICAL to ``replay_trace``.
    2. ``optimize_exhaustive`` achieves cost <= EVERY legal policy from an independent Cartesian oracle.
    """
    pack, rule = get_model_rule("claude-sonnet-4-5")
    pre = _precompute_requests(reqs)
    max_b = max(len(r.blocks) for r in reqs)
    candidates = [*range(max_b), -1]

    best_pol, best_cost, _ = optimize_exhaustive(
        reqs, model_id="claude-sonnet-4-5", rulepack=pack, candidate_indices=candidates
    )
    best_full = replay_trace(
        reqs, model_id="claude-sonnet-4-5", policy=best_pol, rulepack=pack, calibrate=False
    )
    assert best_full.total_cost_nanodollars == best_cost

    for bps in _independent_all_legal_policies(candidates, max_bp=4):
        if not _is_policy_legal_for_pre(bps, pre):
            continue
        fast_c = _fast_replay_cost(pre, bps, rule)
        pol = CachePolicy(
            name="p",
            breakpoints=[BreakpointAssignment(boundary_index=i, ttl=t) for i, t in bps],
        )
        full_c = replay_trace(
            reqs, model_id="claude-sonnet-4-5", policy=pol, rulepack=pack, calibrate=False
        ).total_cost_nanodollars
        assert fast_c == full_c
        assert best_cost <= full_c
