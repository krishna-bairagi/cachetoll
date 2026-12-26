"""25-case CacheTollBench suite verifying exact mixed-TTL savings, regressions, concurrency, lookback, calibration & AST lint."""

from __future__ import annotations

import time
from collections.abc import Callable

from cachetoll.lint.ast_linter import lint_source
from cachetoll.models import (
    BenchCaseResult,
    BenchSummary,
    BreakpointAssignment,
    CachePolicy,
    CalibrationStatus,
    LintTier,
    ObservedUsage,
    OptimalityStatus,
    PromptBlock,
    TraceRequest,
    TTLTier,
)
from cachetoll.opt.optimizer import compare_policy_regression, optimize_workload
from cachetoll.rules.loader import UnsupportedModelError, get_model_rule
from cachetoll.sim.replay import PolicyValidationError, replay_trace, validate_policy


def build_mixed_ttl_workload(*, timestamps_s: list[float]) -> list[TraceRequest]:
    """Canonical 3-block workload (8k permanent system + 8k doc reused twice + 1k unique question)."""
    docs = ["doc_A", "doc_A", "doc_B", "doc_B", "doc_C", "doc_C"]
    reqs: list[TraceRequest] = []
    for idx, (ts, doc) in enumerate(zip(timestamps_s, docs, strict=True)):
        reqs.append(
            TraceRequest(
                request_id=f"req_{idx}",
                timestamp_s=ts,
                blocks=[
                    PromptBlock(
                        block_id="sys", section="system", content_hash="sys_v1", tokens=8000
                    ),
                    PromptBlock(block_id="doc", section="message", content_hash=doc, tokens=8000),
                    PromptBlock(
                        block_id="q", section="message", content_hash=f"q_{idx}", tokens=1000
                    ),
                ],
            )
        )
    return reqs


def run_benchmark() -> BenchSummary:
    """Run all 25 calibrated CacheTollBench cases covering economics, physics, calibration, and AST lint."""
    t0 = time.perf_counter()
    results: list[BenchCaseResult] = []

    def _run_case(case_id: str, category: str, fn: Callable[[], tuple[bool, str]]) -> None:
        c0 = time.perf_counter()
        ok, msg = fn()
        results.append(
            BenchCaseResult(
                case_id=case_id,
                category=category,
                passed=ok,
                details=msg,
                duration_ms=round((time.perf_counter() - c0) * 1000.0, 2),
            )
        )

    # 1. Mixed 1h + 5m beats uniform 5m by 17.5% on spaced requests (0, 1, 10, 11, 20, 21 min)
    def _case_mixed_wins() -> tuple[bool, str]:
        reqs = build_mixed_ttl_workload(timestamps_s=[0, 60, 600, 660, 1200, 1260])
        rep = optimize_workload(reqs, model_id="unit-1x-model", workload_name="spaced_6req")
        ok = (
            rep.optimality_status == OptimalityStatus.EXACT_OPTIMAL
            and abs(rep.optimal_replay.total_base_token_equivalents - 58400.0) < 0.01
            and rep.savings_vs_best_uniform_pct >= 17.0
            and [(b.boundary_index, b.ttl) for b in rep.optimal_policy.breakpoints]
            == [(0, TTLTier.TTL_1H), (1, TTLTier.TTL_5M)]
        )
        return (
            ok,
            f"opt={rep.optimal_replay.total_base_token_equivalents} vs_uniform={rep.savings_vs_best_uniform_pct}%",
        )

    # 2. Same mixed policy costs 11.45% MORE on 30s bursty cadence (uniform 5m wins at 52,400!)
    def _case_bursty_5m_wins() -> tuple[bool, str]:
        reqs = build_mixed_ttl_workload(timestamps_s=[0, 30, 60, 90, 120, 150])
        rep = optimize_workload(reqs, model_id="unit-1x-model", workload_name="bursty_30s")
        mixed_pol = CachePolicy(
            name="mixed",
            breakpoints=[
                BreakpointAssignment(boundary_index=0, ttl=TTLTier.TTL_1H),
                BreakpointAssignment(boundary_index=1, ttl=TTLTier.TTL_5M),
            ],
        )
        passed_reg, reg_pct, _, _ = compare_policy_regression(
            reqs,
            model_id="unit-1x-model",
            baseline_policy=rep.optimal_policy,
            candidate_policy=mixed_pol,
            max_regression_pct=5.0,
        )
        ok = (
            abs(rep.optimal_replay.total_base_token_equivalents - 52400.0) < 0.01
            and (not passed_reg)
            and reg_pct >= 11.0
        )
        return (
            ok,
            f"opt={rep.optimal_replay.total_base_token_equivalents}, mixed_regression=+{reg_pct}%",
        )

    # 3. Caching loses money on one-shot unique prompts -> optimal disables caching!
    def _case_caching_hurts() -> tuple[bool, str]:
        reqs = [
            TraceRequest(
                request_id=f"u_{i}",
                timestamp_s=float(i * 10),
                blocks=[PromptBlock(block_id="p", content_hash=f"uniq_{i}", tokens=4000)],
            )
            for i in range(5)
        ]
        rep = optimize_workload(reqs, model_id="claude-sonnet-4-5")
        ok = rep.caching_hurts_warning is True and len(rep.optimal_policy.breakpoints) == 0
        return ok, f"hurts={rep.caching_hurts_warning}, bps={len(rep.optimal_policy.breakpoints)}"

    # 4. Concurrent in-flight request visibility: req_1 arrives before req_0 finishes write -> MISS!
    def _case_concurrent_in_flight() -> tuple[bool, str]:
        blk = [PromptBlock(block_id="sys", section="system", content_hash="same", tokens=4000)]
        reqs = [
            TraceRequest(request_id="r0", timestamp_s=0.0, response_ready_s=5.0, blocks=blk),
            TraceRequest(request_id="r1", timestamp_s=1.0, response_ready_s=6.0, blocks=blk),
            TraceRequest(request_id="r2", timestamp_s=5.0, response_ready_s=7.0, blocks=blk),
        ]
        pol = CachePolicy(
            name="b0", breakpoints=[BreakpointAssignment(boundary_index=0, ttl=TTLTier.TTL_5M)]
        )
        rep = replay_trace(reqs, model_id="claude-sonnet-4-5", policy=pol)
        ok = (
            rep.concurrent_in_flight_misses == 1
            and rep.per_request[1].concurrent_in_flight_miss is True
            and rep.per_request[1].cache_hit is False
            and rep.per_request[2].cache_hit is True
        )
        return ok, f"in_flight_misses={rep.concurrent_in_flight_misses}"

    # 5-7. Exact 19 / 20 / 21-block backward lookback window tests using sliding last-block (-1) policy!
    def _make_lookback_case(extra_blocks: int, expect_hit: bool) -> Callable[[], tuple[bool, str]]:
        def _fn() -> tuple[bool, str]:
            base = [PromptBlock(block_id="b0", section="system", content_hash="root", tokens=2000)]
            tail = [
                PromptBlock(
                    block_id=f"t{i}", section="message", content_hash=f"msg_{i}", tokens=100
                )
                for i in range(extra_blocks)
            ]
            reqs = [
                TraceRequest(request_id="r0", timestamp_s=0.0, blocks=base),
                TraceRequest(request_id="r1", timestamp_s=10.0, blocks=base + tail),
            ]
            pol = CachePolicy(
                name="auto_tail_5m",
                breakpoints=[BreakpointAssignment(boundary_index=-1, ttl=TTLTier.TTL_5M)],
            )
            rep = replay_trace(reqs, model_id="claude-sonnet-4-5", policy=pol)
            got_hit = rep.per_request[1].cache_hit
            read_tok = rep.per_request[1].read_tokens
            ok = (got_hit is expect_hit) and (read_tok == (2000 if expect_hit else 0))
            return ok, f"lookback_dist={extra_blocks}, hit={got_hit}, read_tokens={read_tok}"

        return _fn

    # 5. Min-cacheable token threshold (Sonnet 1024 vs Haiku 4096 vs Opus 4096) & official Opus $5/MTok pricing
    def _case_min_token_gate() -> tuple[bool, str]:
        def _two(tok: int) -> list[TraceRequest]:
            return [
                TraceRequest(
                    request_id=f"r{i}",
                    timestamp_s=float(i * 10),
                    blocks=[
                        PromptBlock(block_id="s", section="system", content_hash="h", tokens=tok)
                    ],
                )
                for i in range(2)
            ]

        pol = CachePolicy(
            name="b0", breakpoints=[BreakpointAssignment(boundary_index=0, ttl=TTLTier.TTL_5M)]
        )
        r_sonnet_miss = replay_trace(_two(1023), model_id="claude-sonnet-4-5", policy=pol)
        r_sonnet_hit = replay_trace(_two(1024), model_id="claude-sonnet-4-5", policy=pol)
        r_haiku_miss = replay_trace(_two(4095), model_id="claude-haiku-4-5", policy=pol)
        r_haiku_hit = replay_trace(_two(4096), model_id="claude-haiku-4-5", policy=pol)
        r_opus_miss = replay_trace(_two(4095), model_id="claude-opus-4-5", policy=pol)
        r_opus_hit = replay_trace(_two(4096), model_id="claude-opus-4-5", policy=pol)
        ok = (
            r_sonnet_miss.total_read_tokens == 0
            and r_sonnet_hit.total_read_tokens == 1024
            and r_haiku_miss.total_read_tokens == 0
            and r_haiku_hit.total_read_tokens == 4096
            and r_opus_miss.total_read_tokens == 0
            and r_opus_hit.total_read_tokens == 4096
        )
        return (
            ok,
            f"sonnet={r_sonnet_miss.total_read_tokens}/{r_sonnet_hit.total_read_tokens}, "
            f"haiku={r_haiku_miss.total_read_tokens}/{r_haiku_hit.total_read_tokens}, "
            f"opus={r_opus_miss.total_read_tokens}/{r_opus_hit.total_read_tokens}",
        )

    def _case_mixed_ttl_hit_qualification() -> tuple[bool, str]:
        """Anthropic mixed-TTL rule: a 5m cached prefix cannot satisfy a hit before a missed 1h breakpoint."""
        a = PromptBlock(block_id="a", section="system", content_hash="A", tokens=2000)
        b = PromptBlock(block_id="b", section="message", content_hash="B", tokens=2000)
        c = PromptBlock(block_id="c", section="message", content_hash="C", tokens=2000)
        reqs = [
            TraceRequest(request_id="r0", timestamp_s=0.0, blocks=[a]),
            TraceRequest(request_id="r1", timestamp_s=1.0, blocks=[a, b, c]),
        ]
        pol = CachePolicy(
            name="mixed_1h_tail_5m",
            breakpoints=[
                BreakpointAssignment(boundary_index=1, ttl=TTLTier.TTL_1H),
                BreakpointAssignment(boundary_index=-1, ttl=TTLTier.TTL_5M),
            ],
        )
        rep = replay_trace(reqs, model_id="unit-1x-model", policy=pol)
        r1 = rep.per_request[1]
        ok = (
            r1.read_tokens == 0
            and r1.write_1h_tokens == 4000
            and r1.write_5m_tokens == 2000
            and abs(rep.total_base_token_equivalents - 13000.0) < 0.01
        )
        return (
            ok,
            f"r1=(read={r1.read_tokens},w1h={r1.write_1h_tokens},w5m={r1.write_5m_tokens}), tot={rep.total_base_token_equivalents}",
        )

    def _case_opus_official_5usd_pricing() -> tuple[bool, str]:
        reqs = [
            TraceRequest(
                request_id="r0",
                timestamp_s=0.0,
                blocks=[PromptBlock(block_id="s", section="system", content_hash="h", tokens=4096)],
            )
        ]
        rep = replay_trace(reqs, model_id="claude-opus-4-5", policy=CachePolicy(name="none"))
        ok = rep.total_cost_usd == "0.020480" and rep.total_cost_nanodollars == 20_480_000
        return ok, f"opus_4096_usd=${rep.total_cost_usd}"

    # 6. Exact 5m TTL expiry boundary: t=299s HIT, t=300s MISS
    def _case_ttl_5m_boundary() -> tuple[bool, str]:
        blk = [PromptBlock(block_id="s", content_hash="h", tokens=2000)]
        pol = CachePolicy(
            name="b0", breakpoints=[BreakpointAssignment(boundary_index=0, ttl=TTLTier.TTL_5M)]
        )
        r_hit = replay_trace(
            [
                TraceRequest(request_id="r0", timestamp_s=0.0, blocks=blk),
                TraceRequest(request_id="r1", timestamp_s=299.0, blocks=blk),
            ],
            model_id="claude-sonnet-4-5",
            policy=pol,
        )
        r_miss = replay_trace(
            [
                TraceRequest(request_id="r0", timestamp_s=0.0, blocks=blk),
                TraceRequest(request_id="r1", timestamp_s=300.0, blocks=blk),
            ],
            model_id="claude-sonnet-4-5",
            policy=pol,
        )
        ok = r_hit.per_request[1].cache_hit is True and r_miss.per_request[1].cache_hit is False
        return (
            ok,
            f"t299_hit={r_hit.per_request[1].cache_hit}, t300_hit={r_miss.per_request[1].cache_hit}",
        )

    # 7. Exact 1h TTL expiry boundary: t=3599s HIT, t=3600s MISS
    def _case_ttl_1h_boundary() -> tuple[bool, str]:
        blk = [PromptBlock(block_id="s", content_hash="h", tokens=2000)]
        pol = CachePolicy(
            name="b0", breakpoints=[BreakpointAssignment(boundary_index=0, ttl=TTLTier.TTL_1H)]
        )
        r_hit = replay_trace(
            [
                TraceRequest(request_id="r0", timestamp_s=0.0, blocks=blk),
                TraceRequest(request_id="r1", timestamp_s=3599.0, blocks=blk),
            ],
            model_id="claude-sonnet-4-5",
            policy=pol,
        )
        r_miss = replay_trace(
            [
                TraceRequest(request_id="r0", timestamp_s=0.0, blocks=blk),
                TraceRequest(request_id="r1", timestamp_s=3600.0, blocks=blk),
            ],
            model_id="claude-sonnet-4-5",
            policy=pol,
        )
        ok = r_hit.per_request[1].cache_hit is True and r_miss.per_request[1].cache_hit is False
        return (
            ok,
            f"t3599_hit={r_hit.per_request[1].cache_hit}, t3600_hit={r_miss.per_request[1].cache_hit}",
        )

    # 8. TTL refresh-on-hit keeps 5m cache alive across 4-minute intervals for 16 minutes!
    def _case_ttl_refresh() -> tuple[bool, str]:
        blk = [PromptBlock(block_id="s", content_hash="h", tokens=2000)]
        pol = CachePolicy(
            name="b0", breakpoints=[BreakpointAssignment(boundary_index=0, ttl=TTLTier.TTL_5M)]
        )
        reqs = [
            TraceRequest(request_id=f"r{i}", timestamp_s=float(i * 240), blocks=blk)
            for i in range(5)
        ]
        rep = replay_trace(reqs, model_id="claude-sonnet-4-5", policy=pol)
        ok = all(r.cache_hit for r in rep.per_request[1:]) and rep.total_write_5m_tokens == 2000
        return (
            ok,
            f"hits={sum(r.cache_hit for r in rep.per_request)}/4, writes={rep.total_write_5m_tokens}",
        )

    # 9. Calibration CALIBRATED when observed usage matches simulator
    def _case_calibration_pass() -> tuple[bool, str]:
        reqs = [
            TraceRequest(
                request_id="r0",
                timestamp_s=0.0,
                blocks=[
                    PromptBlock(
                        block_id="s", content_hash="h", tokens=2000, explicit_ttl=TTLTier.TTL_5M
                    ),
                    PromptBlock(block_id="u", content_hash="u0", tokens=500),
                ],
                observed_usage=ObservedUsage(
                    input_tokens=500, cache_creation_input_tokens=2000, cache_read_input_tokens=0
                ),
            ),
            TraceRequest(
                request_id="r1",
                timestamp_s=30.0,
                blocks=[
                    PromptBlock(
                        block_id="s", content_hash="h", tokens=2000, explicit_ttl=TTLTier.TTL_5M
                    ),
                    PromptBlock(block_id="u", content_hash="u1", tokens=500),
                ],
                observed_usage=ObservedUsage(
                    input_tokens=500, cache_creation_input_tokens=0, cache_read_input_tokens=2000
                ),
            ),
        ]
        rep = optimize_workload(reqs, model_id="claude-sonnet-4-5")
        ok = (
            rep.calibration_status == CalibrationStatus.CALIBRATED and rep.savings_certified is True
        )
        return ok, f"cal={rep.calibration_status.value}, certified={rep.savings_certified}"

    # 10. Calibration DIVERGENT_WITHHELD refuses to certify savings!
    def _case_calibration_withheld() -> tuple[bool, str]:
        reqs = [
            TraceRequest(
                request_id="r0",
                timestamp_s=0.0,
                blocks=[
                    PromptBlock(
                        block_id="s", content_hash="h", tokens=2000, explicit_ttl=TTLTier.TTL_5M
                    ),
                    PromptBlock(block_id="u", content_hash="u0", tokens=500),
                ],
                observed_usage=ObservedUsage(
                    input_tokens=2500, cache_creation_input_tokens=0, cache_read_input_tokens=0
                ),
            ),
        ]
        rep = optimize_workload(reqs, model_id="claude-sonnet-4-5")
        ok = (
            rep.calibration_status == CalibrationStatus.DIVERGENT_WITHHELD
            and rep.savings_certified is False
        )
        return ok, f"cal={rep.calibration_status.value}, certified={rep.savings_certified}"

    # 11. Unknown model fails loudly with UnsupportedModelError
    def _case_unknown_model_loud() -> tuple[bool, str]:
        try:
            get_model_rule("unknown-mystery-model-99")
            return False, "Did not raise UnsupportedModelError"
        except UnsupportedModelError:
            return True, "Raised UnsupportedModelError cleanly"

    # 12. Invalid non-monotonic policy (5m before 1h) rejected
    def _case_reject_non_monotonic_ttl() -> tuple[bool, str]:
        _, rule = get_model_rule("claude-sonnet-4-5")
        bad = CachePolicy(
            name="bad",
            breakpoints=[
                BreakpointAssignment(boundary_index=0, ttl=TTLTier.TTL_5M),
                BreakpointAssignment(boundary_index=1, ttl=TTLTier.TTL_1H),
            ],
        )
        try:
            validate_policy(bad, rule)
            return False, "Accepted 5m before 1h"
        except PolicyValidationError:
            return True, "Rejected 5m before 1h cleanly"

    # 13. Invalid >4 breakpoints rejected
    def _case_reject_over_4_bps() -> tuple[bool, str]:
        _, rule = get_model_rule("claude-sonnet-4-5")
        bad = CachePolicy(
            name="bad5",
            breakpoints=[
                BreakpointAssignment(boundary_index=i, ttl=TTLTier.TTL_5M) for i in range(5)
            ],
        )
        try:
            validate_policy(bad, rule)
            return False, "Accepted 5 breakpoints"
        except PolicyValidationError:
            return True, "Rejected 5 breakpoints cleanly"

    # 14. First-divergence attribution pinpoints exact mutated block
    def _case_first_divergence() -> tuple[bool, str]:
        reqs = [
            TraceRequest(
                request_id="r0",
                timestamp_s=0.0,
                blocks=[
                    PromptBlock(block_id="b0", content_hash="same0", tokens=1500),
                    PromptBlock(block_id="b1", content_hash="same1", tokens=1500),
                    PromptBlock(block_id="b2", content_hash="v1", tokens=1000),
                ],
            ),
            TraceRequest(
                request_id="r1",
                timestamp_s=10.0,
                blocks=[
                    PromptBlock(block_id="b0", content_hash="same0", tokens=1500),
                    PromptBlock(block_id="b1", content_hash="MUTATED", tokens=1500),
                    PromptBlock(block_id="b2", content_hash="v1", tokens=1000),
                ],
            ),
        ]
        rep = replay_trace(reqs, model_id="claude-sonnet-4-5", policy=CachePolicy(name="none"))
        ok = rep.per_request[1].first_divergence_block == 1
        return ok, f"first_div={rep.per_request[1].first_divergence_block}"

    # 15-20. Tiered AST Linter Cases (BUSTS, MAYBE, UNKNOWN, CLEAN)
    def _case_ast_busts_datetime() -> tuple[bool, str]:
        src = "import datetime\ndef build_system_prompt():\n    return f'Now: {datetime.datetime.now()}'\n"
        fs = lint_source(src)
        ok = any(f.tier == LintTier.BUSTS and "datetime.now" in f.rule_id for f in fs)
        return ok, f"findings={[(f.tier.value, f.rule_id) for f in fs]}"

    def _case_ast_busts_uuid() -> tuple[bool, str]:
        src = "import uuid\ndef make_prompt():\n    req_id = uuid.uuid4()\n    system_prompt = f'id={req_id}'\n    return system_prompt\n"
        fs = lint_source(src)
        ok = any(f.tier == LintTier.BUSTS and "uuid" in f.rule_id for f in fs)
        return ok, f"findings={[(f.tier.value, f.rule_id) for f in fs]}"

    def _case_ast_busts_set() -> tuple[bool, str]:
        src = "def build_tool_prompt(names):\n    tools_prompt = ','.join({n for n in names})\n    return tools_prompt\n"
        fs = lint_source(src)
        ok = any(f.tier == LintTier.BUSTS and "set" in f.rule_id for f in fs)
        return ok, f"findings={[(f.tier.value, f.rule_id) for f in fs]}"

    def _case_ast_maybe_json() -> tuple[bool, str]:
        src = "import json\ndef build_tools_schema(d):\n    return json.dumps(d)\n"
        fs = lint_source(src)
        ok = any(f.tier == LintTier.MAYBE and f.rule_id == "unsorted_json_dumps" for f in fs)
        return ok, f"findings={[(f.tier.value, f.rule_id) for f in fs]}"

    def _case_ast_unknown_external() -> tuple[bool, str]:
        src = (
            "from pathlib import Path\ndef load_system_prompt(p):\n    return Path(p).read_text()\n"
        )
        fs = lint_source(src)
        ok = any(f.tier == LintTier.UNKNOWN for f in fs)
        return ok, f"findings={[(f.tier.value, f.rule_id) for f in fs]}"

    def _case_ast_clean_sorted_json() -> tuple[bool, str]:
        src = "import json\ndef build_tools_schema(d):\n    return json.dumps(d, sort_keys=True)\n"
        fs = lint_source(src)
        ok = len(fs) == 0
        return ok, f"findings={len(fs)}"

    _run_case("mixed_ttl_saves_17_5_pct_spaced", "economics", _case_mixed_wins)
    _run_case("bursty_30s_uniform_5m_beats_mixed_11_5_pct", "economics", _case_bursty_5m_wins)
    _run_case("caching_hurts_unique_workload", "economics", _case_caching_hurts)
    _run_case("concurrent_in_flight_visibility_miss", "physics", _case_concurrent_in_flight)
    _run_case("lookback_19_blocks_hits", "physics", _make_lookback_case(19, True))
    _run_case("lookback_20_blocks_misses", "physics", _make_lookback_case(20, False))
    _run_case("lookback_21_blocks_misses", "physics", _make_lookback_case(21, False))
    _run_case(
        "mixed_ttl_5m_hit_excluded_before_missed_1h", "physics", _case_mixed_ttl_hit_qualification
    )
    _run_case("min_cacheable_token_gate_sonnet_haiku_opus", "physics", _case_min_token_gate)
    _run_case("opus_4_5_official_5usd_pricing", "rules", _case_opus_official_5usd_pricing)
    _run_case("exact_5m_ttl_expiry_299_vs_300", "physics", _case_ttl_5m_boundary)
    _run_case("exact_1h_ttl_expiry_3599_vs_3600", "physics", _case_ttl_1h_boundary)
    _run_case("ttl_refresh_on_hit_extends_lifetime", "physics", _case_ttl_refresh)
    _run_case("calibration_pass_certifies_savings", "calibration", _case_calibration_pass)
    _run_case(
        "calibration_divergent_withholds_certificate", "calibration", _case_calibration_withheld
    )
    _run_case("unknown_model_fails_loudly", "rules", _case_unknown_model_loud)
    _run_case("reject_non_monotonic_5m_before_1h", "rules", _case_reject_non_monotonic_ttl)
    _run_case("reject_more_than_4_breakpoints", "rules", _case_reject_over_4_bps)
    _run_case("first_divergence_block_attribution", "forensics", _case_first_divergence)
    _run_case("ast_busts_datetime_now", "lint", _case_ast_busts_datetime)
    _run_case("ast_busts_uuid4_indirect_taint", "lint", _case_ast_busts_uuid)
    _run_case("ast_busts_unsorted_set_comp", "lint", _case_ast_busts_set)
    _run_case("ast_maybe_unsorted_json_dumps", "lint", _case_ast_maybe_json)
    _run_case("ast_unknown_external_file_read", "lint", _case_ast_unknown_external)
    _run_case("ast_clean_sorted_json_dumps", "lint", _case_ast_clean_sorted_json)

    total_ms = round(max(0.001, (time.perf_counter() - t0) * 1000.0), 2)
    passed = sum(1 for r in results if r.passed)
    failed = len(results) - passed
    return BenchSummary(
        total_cases=len(results),
        passed_cases=passed,
        failed_cases=failed,
        accuracy=round(passed / max(1, len(results)), 4),
        total_duration_ms=total_ms,
        cases=results,
    )
