"""Exact mixed-TTL prompt-cache breakpoint optimizer with exhaustive reference oracle.

Semantics-preservation guarantee:
  Modifies ONLY ``cache_control`` breakpoint positions and TTLs (``none`` / ``5m`` / ``1h``).
  NEVER reorders messages, reorders tool definitions, relocates dynamic content, or compacts history.

Mathematical enumeration:
  For ``n`` eligible ordered boundaries and at most ``K`` (4) breakpoints, the exact number of
  legal monotonic mixed-TTL policies (where all ``1h`` breakpoints precede all ``5m`` breakpoints) is:
      sum_{k=0}^{min(K, n)} C(n, k) * (k + 1)
"""

from __future__ import annotations

import time
from collections.abc import Iterator
from decimal import ROUND_HALF_UP, Decimal
from itertools import combinations

from cachetoll.models import (
    BaselineComparison,
    BreakpointAssignment,
    CachePolicy,
    CalibrationStatus,
    ModelCacheRule,
    OptimalityStatus,
    OptimizationReport,
    ReplayReport,
    RulePack,
    TraceRequest,
    TTLTier,
)
from cachetoll.rules.loader import get_model_rule
from cachetoll.sim.replay import (
    PolicyValidationError,
    _compute_prefix_hashes_and_cum_tokens,
    nanodollars_to_usd_str,
    replay_observed_trace,
    replay_trace,
    sec_to_us,
)


def _boundary_order_key(idx: int) -> tuple[int, int]:
    """Order fixed indices strictly ascending, with sliding last-block (-1) placed last."""
    return (1, 0) if idx == -1 else (0, idx)


def _policy_sort_key(
    cost_scaled: int, bps: tuple[tuple[int, TTLTier], ...]
) -> tuple[int, int, tuple[tuple[int, int], ...], tuple[int, ...]]:
    """Deterministic tie-breaking: lowest exact scaled cost -> fewest breakpoints -> earliest indices -> shorter TTL."""
    return (
        cost_scaled,
        len(bps),
        tuple(_boundary_order_key(idx) for idx, _ in bps),
        tuple(1 if ttl == TTLTier.TTL_5M else 2 for _, ttl in bps),
    )


def enumerate_legal_policies(
    candidate_indices: list[int],
    *,
    max_breakpoints: int = 4,
    allowed_ttls: tuple[TTLTier, ...] = (TTLTier.TTL_1H, TTLTier.TTL_5M),
) -> Iterator[tuple[tuple[int, TTLTier], ...]]:
    """Yield every structurally legal monotonic breakpoint assignment over ``candidate_indices``."""
    if max_breakpoints < 0:
        raise ValueError(f"max_breakpoints must be >= 0; got {max_breakpoints}.")
    for idx in candidate_indices:
        if idx < -1:
            raise ValueError(f"Candidate boundary index must be >= -1; got {idx}.")
    unique_ttls = tuple(dict.fromkeys(t for t in allowed_ttls if t != TTLTier.NONE))
    if not unique_ttls:
        raise ValueError("allowed_ttls must contain at least one active TTL tier (5m or 1h).")

    ordered = sorted(set(candidate_indices), key=_boundary_order_key)
    yield ()  # k = 0 (caching disabled)
    max_k = min(max_breakpoints, len(ordered))
    has_1h = TTLTier.TTL_1H in unique_ttls
    has_5m = TTLTier.TTL_5M in unique_ttls
    for k in range(1, max_k + 1):
        for combo in combinations(ordered, k):
            if has_1h and has_5m:
                for m in range(k + 1):
                    yield tuple(
                        (idx, TTLTier.TTL_1H if pos < m else TTLTier.TTL_5M)
                        for pos, idx in enumerate(combo)
                    )
            elif has_1h:
                yield tuple((idx, TTLTier.TTL_1H) for idx in combo)
            elif has_5m:
                yield tuple((idx, TTLTier.TTL_5M) for idx in combo)


# Precomputed tuple per request: (ts_us, visible_from_us, hashes, cum_tokens, block_tokens, last_nonempty_idx)
_PreReq = tuple[int, int, list[str], list[int], list[int], int]


def _precompute_requests(requests: list[TraceRequest]) -> list[_PreReq]:
    ordered = sorted(enumerate(requests), key=lambda kv: (sec_to_us(kv[1].timestamp_s), kv[0]))
    out: list[_PreReq] = []
    for _, req in ordered:
        hashes, cum, toks = _compute_prefix_hashes_and_cum_tokens(req)
        ts_us = sec_to_us(req.timestamp_s)
        vis_us = sec_to_us(req.response_ready_s) if req.response_ready_s is not None else ts_us + 1
        last_ne = -1
        for i in range(len(toks) - 1, -1, -1):
            if toks[i] > 0:
                last_ne = i
                break
        out.append((ts_us, vis_us, hashes, cum, toks, last_ne))
    return out


def _discover_eligible_boundaries_pre(pre: list[_PreReq], rule: ModelCacheRule) -> list[int]:
    """O(N * B) discovery of every boundary reaching ``min_cacheable_tokens`` (+ ``-1`` if lengths vary)."""
    eligible_set: set[int] = set()
    lengths: set[int] = set()
    tail_eligible = False
    for _, _, _, cum, _, last_ne in pre:
        n = len(cum)
        if n > 0:
            lengths.add(n)
            for idx in range(n):
                if cum[idx] >= rule.min_cacheable_tokens:
                    eligible_set.add(idx)
            if last_ne >= 0 and cum[last_ne] >= rule.min_cacheable_tokens:
                tail_eligible = True
    eligible = sorted(eligible_set)
    if len(lengths) > 1 and tail_eligible:
        eligible.append(-1)
    return eligible


def _is_policy_legal_for_pre(bps: tuple[tuple[int, TTLTier], ...], pre: list[_PreReq]) -> bool:
    """Check request-specific sliding-tail collision legality across all requests."""
    if not bps:
        return True
    has_tail = bps[-1][0] == -1
    if not has_tail or len(bps) == 1:
        return True
    tail_ttl = bps[-1][1]
    fixed = bps[:-1]
    for _, _, _, _, _, last_ne in pre:
        if last_ne < 0:
            continue
        for f_idx, f_ttl in fixed:
            if f_idx == last_ne and f_ttl != tail_ttl:
                return False
    return True


def _fast_replay_cost_bps(
    pre: list[_PreReq],
    bps: tuple[tuple[int, TTLTier], ...],
    rule: ModelCacheRule,
) -> int:
    """Fast exact integer kernel returning aggregate ``total_base_token_equivalents_bps``
    (bit-identical to ``replay_trace``).
    """
    if not bps:
        return sum(cum[-1] for _, _, _, cum, _, _ in pre if cum) * 10_000

    # Cache table: prefix_hash -> list of [ttl_us, visible_from_us, expires_at_us]
    cache: dict[str, list[list[int]]] = {}
    tot_bps = 0
    min_tok = rule.min_cacheable_tokens
    lookback = rule.lookback_blocks
    w5_bps = rule.write_5m_bps
    w1h_bps = rule.write_1h_bps
    r_bps = rule.read_bps
    ttl5_us = rule.ttl_5m_seconds * 1_000_000
    ttl1h_us = rule.ttl_1h_seconds * 1_000_000

    for ts_us, vis_us, hashes, cum, _, last_ne in pre:
        n_blocks = len(cum)
        if n_blocks == 0:
            continue
        req_total = cum[-1]

        # Resolve breakpoints onto this request shape (matching resolve_request_breakpoints)
        resolved_map: dict[int, TTLTier] = {}
        for raw_idx, tier in bps:
            r_idx = last_ne if raw_idx == -1 else raw_idx
            if 0 <= r_idx < n_blocks and r_idx not in resolved_map:
                resolved_map[r_idx] = tier
        eligible = [
            (
                r_idx,
                ttl1h_us if resolved_map[r_idx] == TTLTier.TTL_1H else ttl5_us,
                resolved_map[r_idx],
            )
            for r_idx in sorted(resolved_map)
            if cum[r_idx] >= min_tok
        ]
        if not eligible:
            tot_bps += req_total * 10_000
            continue

        best_hit_idx = -1
        best_entry: list[int] | None = None
        for bp_idx, _, _ in reversed(eligible):
            lo = bp_idx - lookback + 1
            if lo < 0:
                lo = 0
            for pos in range(bp_idx, lo - 1, -1):
                if cum[pos] < min_tok or pos <= best_hit_idx:
                    break
                entries = cache.get(hashes[pos])
                if not entries:
                    continue
                live = [e for e in entries if ts_us < e[2]]
                if len(live) != len(entries):
                    if live:
                        cache[hashes[pos]] = live
                    else:
                        del cache[hashes[pos]]
                        continue
                min_req_ttl = 0
                for other_idx, other_ttl_us, _ in eligible:
                    if other_idx >= pos and other_ttl_us > min_req_ttl:
                        min_req_ttl = other_ttl_us
                chosen: list[int] | None = None
                for e in live:
                    if (
                        e[1] <= ts_us
                        and e[0] >= min_req_ttl
                        and (chosen is None or (e[2], e[0]) > (chosen[2], chosen[0]))
                    ):
                        chosen = e
                if chosen is not None:
                    best_hit_idx = pos
                    best_entry = chosen
                    break

        if best_hit_idx >= 0 and best_entry is not None:
            new_exp = ts_us + best_entry[0]
            if new_exp > best_entry[2]:
                best_entry[2] = new_exp
            read_tokens = cum[best_hit_idx]
        else:
            read_tokens = 0

        write_5m = 0
        write_1h = 0
        written = read_tokens
        for bp_idx, ttl_us, tier in eligible:
            if bp_idx <= best_hit_idx:
                continue
            delta = cum[bp_idx] - written
            if delta > 0:
                if tier == TTLTier.TTL_1H:
                    write_1h += delta
                else:
                    write_5m += delta
                written = cum[bp_idx]
                cache.setdefault(hashes[bp_idx], []).append([ttl_us, vis_us, ts_us + ttl_us])

        uncached = req_total - written
        if uncached < 0:
            uncached = 0
        tot_bps += uncached * 10_000 + write_5m * w5_bps + write_1h * w1h_bps + read_tokens * r_bps

    return tot_bps


def _fast_replay_cost(
    pre: list[_PreReq],
    bps: tuple[tuple[int, TTLTier], ...],
    rule: ModelCacheRule,
) -> int:
    """Exact aggregate nanodollar cost (bit-identical to ``replay_trace(...).total_cost_nanodollars``)."""
    tot_bps = _fast_replay_cost_bps(pre, bps, rule)
    return (tot_bps * rule.base_input_nanodollars_per_token + 5_000) // 10_000


def optimize_exhaustive(
    requests: list[TraceRequest],
    *,
    model_id: str,
    rulepack: RulePack | None = None,
    candidate_indices: list[int] | None = None,
    allowed_ttls: tuple[TTLTier, ...] = (TTLTier.TTL_1H, TTLTier.TTL_5M),
) -> tuple[CachePolicy, int, int]:
    """Exhaustive reference oracle evaluating EVERY request-legal monotonic policy over ``candidate_indices``.

    Returns ``(best_policy, best_cost_nanodollars, policies_evaluated)``.
    """
    _, rule = get_model_rule(model_id, rulepack=rulepack)
    unique_ttls = tuple(dict.fromkeys(t for t in allowed_ttls if t != TTLTier.NONE))
    if not unique_ttls:
        raise ValueError("allowed_ttls must contain at least one active TTL tier (5m or 1h).")

    pre = _precompute_requests(requests)
    indices = (
        sorted(set(candidate_indices), key=_boundary_order_key)
        if candidate_indices is not None
        else _discover_eligible_boundaries_pre(pre, rule)
    )
    best_key: tuple[int, int, tuple[tuple[int, int], ...], tuple[int, ...]] | None = None
    best_bps: tuple[tuple[int, TTLTier], ...] = ()
    best_scaled = 0
    evaluated = 0
    base_nano = rule.base_input_nanodollars_per_token

    for bps in enumerate_legal_policies(
        indices, max_breakpoints=rule.max_breakpoints, allowed_ttls=unique_ttls
    ):
        if not _is_policy_legal_for_pre(bps, pre):
            continue
        evaluated += 1
        cost_bps = _fast_replay_cost_bps(pre, bps, rule)
        cost_scaled = cost_bps * base_nano
        key = _policy_sort_key(cost_scaled, bps)
        if best_key is None or key < best_key:
            best_key = key
            best_bps = bps
            best_scaled = cost_scaled

    best_nano = (best_scaled + 5_000) // 10_000
    pol_name = "optimal_mixed_ttl" if len(unique_ttls) == 2 else f"optimal_{unique_ttls[0].value}"
    pol = CachePolicy(
        name=pol_name,
        breakpoints=[BreakpointAssignment(boundary_index=i, ttl=t) for i, t in best_bps],
    )
    return pol, best_nano, evaluated


def _select_bounded_candidates(
    pre: list[_PreReq], eligible: list[int], max_candidates: int, rule: ModelCacheRule
) -> list[int]:
    """Select high-value structural boundaries using physically realizable TTL-aware reuse."""
    if max_candidates <= 0:
        return []
    ttl1h_us = rule.ttl_1h_seconds * 1_000_000
    scores: dict[int, int] = {}
    for idx in eligible:
        # Track last (ts_us, vis_us) seen for each hash at this boundary
        last_seen: dict[str, tuple[int, int]] = {}
        realizable_tokens = 0
        for ts_us, vis_us, hashes, cum, _, last_ne in pre:
            r_idx = last_ne if idx == -1 else idx
            if 0 <= r_idx < len(hashes) and cum[r_idx] >= rule.min_cacheable_tokens:
                h = hashes[r_idx]
                prev = last_seen.get(h)
                if prev is not None:
                    prev_ts, prev_vis = prev
                    if ts_us >= prev_vis and (ts_us - prev_ts) < ttl1h_us:
                        realizable_tokens += cum[r_idx]
                last_seen[h] = (ts_us, vis_us)
        scores[idx] = realizable_tokens
    ranked = sorted(eligible, key=lambda i: (-scores[i], _boundary_order_key(i)))
    return sorted(ranked[:max_candidates], key=_boundary_order_key)


def _longest_stable_prefix_index(pre: list[_PreReq], eligible: list[int]) -> int | None:
    """Find the deepest eligible fixed boundary whose prefix hash is invariant across all requests."""
    if not pre or not eligible:
        return None
    stable: int | None = None
    for idx in eligible:
        if idx < 0:
            continue
        if all(idx < len(hashes) for _, _, hashes, _, _, _ in pre):
            first_h = pre[0][2][idx]
            if all(hashes[idx] == first_h for _, _, hashes, _, _, _ in pre):
                stable = idx
    return stable


def _make_baseline_row(name: str, rep: ReplayReport, opt_cost_nano: int) -> BaselineComparison:
    if opt_cost_nano > 0:
        delta_dec = (Decimal(rep.total_cost_nanodollars - opt_cost_nano) * Decimal(100)) / Decimal(
            opt_cost_nano
        )
        delta_pct = float(delta_dec.quantize(Decimal("0.01"), rounding=ROUND_HALF_UP))
    else:
        delta_pct = 0.0
    return BaselineComparison(
        strategy_name=name,
        policy=rep.policy,
        total_cost_usd=rep.total_cost_usd,
        total_cost_nanodollars=rep.total_cost_nanodollars,
        total_base_token_equivalents=rep.total_base_token_equivalents,
        cache_hit_rate=rep.cache_hit_rate,
        delta_vs_optimal_pct=delta_pct,
    )


def optimize_workload(
    requests: list[TraceRequest],
    *,
    model_id: str,
    workload_name: str = "workload",
    rulepack: RulePack | None = None,
    max_exact_boundaries: int = 16,
    calibration_tolerance_pct: float = 5.0,
    min_calibration_coverage: float = 0.5,
) -> OptimizationReport:
    """Find the optimal mixed-TTL policy, calibrate historical observed usage, and compare all baselines."""
    if max_exact_boundaries < 0:
        raise ValueError(f"max_exact_boundaries must be >= 0; got {max_exact_boundaries}.")
    t0 = time.perf_counter()
    pack, rule = get_model_rule(model_id, rulepack=rulepack)
    notes: list[str] = []

    # 1. Calibrate against historical observed usage using per-request recorded markers
    try:
        cal_replay = replay_observed_trace(
            requests,
            model_id=model_id,
            rulepack=pack,
            calibration_tolerance_pct=calibration_tolerance_pct,
        )
        cal_status = cal_replay.calibration_status
        cal_coverage = cal_replay.calibration_coverage_ratio
        notes.extend(cal_replay.calibration_notes)
    except PolicyValidationError as exc:
        cal_status = CalibrationStatus.DIVERGENT_WITHHELD
        cal_coverage = 0.0
        notes.append(f"Recorded trace markers failed validation during calibration: {exc}")

    # 2. Discover eligible boundaries in O(N * B)
    pre = _precompute_requests(requests)
    eligible = _discover_eligible_boundaries_pre(pre, rule)
    if len(eligible) <= max_exact_boundaries:
        search_indices = eligible
        opt_status = OptimalityStatus.EXACT_OPTIMAL
    else:
        search_indices = _select_bounded_candidates(pre, eligible, max_exact_boundaries, rule)
        opt_status = OptimalityStatus.BOUNDED_BEST
        notes.append(
            f"Workload has {len(eligible)} eligible boundaries (> exact cap {max_exact_boundaries}); "
            f"searched top {len(search_indices)} TTL-aware boundaries (BOUNDED_BEST, unknown optimality gap)."
        )

    # 3. Single-pass optimization tracking best mixed, best uniform 5m, and best uniform 1h simultaneously
    base_nano = rule.base_input_nanodollars_per_token
    best_mixed_key: tuple[int, int, tuple[tuple[int, int], ...], tuple[int, ...]] | None = None
    best_mixed_bps: tuple[tuple[int, TTLTier], ...] = ()
    best_mixed_scaled = 0

    best_u5_key: tuple[int, int, tuple[tuple[int, int], ...], tuple[int, ...]] | None = None
    best_u5_bps: tuple[tuple[int, TTLTier], ...] = ()

    best_u1h_key: tuple[int, int, tuple[tuple[int, int], ...], tuple[int, ...]] | None = None
    best_u1h_bps: tuple[tuple[int, TTLTier], ...] = ()

    evaluated = 0
    for bps in enumerate_legal_policies(
        search_indices,
        max_breakpoints=rule.max_breakpoints,
        allowed_ttls=(TTLTier.TTL_1H, TTLTier.TTL_5M),
    ):
        if not _is_policy_legal_for_pre(bps, pre):
            continue
        evaluated += 1
        cost_bps = _fast_replay_cost_bps(pre, bps, rule)
        cost_scaled = cost_bps * base_nano
        key = _policy_sort_key(cost_scaled, bps)
        if best_mixed_key is None or key < best_mixed_key:
            best_mixed_key = key
            best_mixed_bps = bps
            best_mixed_scaled = cost_scaled
        if all(t == TTLTier.TTL_5M for _, t in bps) and (best_u5_key is None or key < best_u5_key):
            best_u5_key = key
            best_u5_bps = bps
        if all(t == TTLTier.TTL_1H for _, t in bps) and (
            best_u1h_key is None or key < best_u1h_key
        ):
            best_u1h_key = key
            best_u1h_bps = bps

    opt_policy = CachePolicy(
        name="optimal_mixed_ttl",
        breakpoints=[BreakpointAssignment(boundary_index=i, ttl=t) for i, t in best_mixed_bps],
    )
    opt_replay = replay_trace(
        requests, model_id=model_id, policy=opt_policy, rulepack=pack, calibrate=False
    )
    # Cross-check fast kernel against full replay engine (detects any future kernel drift immediately!)
    assert opt_replay.total_base_token_equivalents_bps * base_nano == best_mixed_scaled, (
        "Internal kernel parity violation between _fast_replay_cost_bps and replay_trace"
    )

    u5_pol = CachePolicy(
        name="best_uniform_5m",
        breakpoints=[BreakpointAssignment(boundary_index=i, ttl=t) for i, t in best_u5_bps],
    )
    u1h_pol = CachePolicy(
        name="best_uniform_1h",
        breakpoints=[BreakpointAssignment(boundary_index=i, ttl=t) for i, t in best_u1h_bps],
    )

    # 4. Standard named baselines (respecting rule.max_breakpoints!)
    no_cache_pol = CachePolicy(name="no_cache", breakpoints=[])
    can_place_bp = rule.max_breakpoints >= 1 and bool(eligible)
    auto_pol = CachePolicy(
        name="auto_last_block_5m",
        breakpoints=[BreakpointAssignment(boundary_index=-1, ttl=TTLTier.TTL_5M)]
        if can_place_bp
        else [],
    )
    stable_idx = _longest_stable_prefix_index(pre, eligible)
    stable_5m_pol = CachePolicy(
        name="longest_stable_prefix_5m",
        breakpoints=[BreakpointAssignment(boundary_index=stable_idx, ttl=TTLTier.TTL_5M)]
        if (can_place_bp and stable_idx is not None)
        else [],
    )
    stable_1h_pol = CachePolicy(
        name="longest_stable_prefix_1h",
        breakpoints=[BreakpointAssignment(boundary_index=stable_idx, ttl=TTLTier.TTL_1H)]
        if (can_place_bp and stable_idx is not None)
        else [],
    )

    rep_no_cache = replay_trace(
        requests, model_id=model_id, policy=no_cache_pol, rulepack=pack, calibrate=False
    )
    rep_auto = replay_trace(
        requests, model_id=model_id, policy=auto_pol, rulepack=pack, calibrate=False
    )
    rep_s5 = replay_trace(
        requests, model_id=model_id, policy=stable_5m_pol, rulepack=pack, calibrate=False
    )
    rep_s1h = replay_trace(
        requests, model_id=model_id, policy=stable_1h_pol, rulepack=pack, calibrate=False
    )
    rep_u5 = replay_trace(
        requests, model_id=model_id, policy=u5_pol, rulepack=pack, calibrate=False
    )
    rep_u1h = replay_trace(
        requests, model_id=model_id, policy=u1h_pol, rulepack=pack, calibrate=False
    )

    # 5. Incumbent invariant (P0-11): selected policy must NEVER be worse than any evaluated legal baseline!
    incumbent_candidates = [
        (opt_policy, opt_replay),
        (no_cache_pol, rep_no_cache),
        (auto_pol, rep_auto),
        (stable_5m_pol, rep_s5),
        (stable_1h_pol, rep_s1h),
        (u5_pol, rep_u5),
        (u1h_pol, rep_u1h),
    ]
    for cand_pol, cand_rep in incumbent_candidates[1:]:
        cand_bps = tuple((b.boundary_index, b.ttl) for b in cand_pol.breakpoints)
        cand_key = _policy_sort_key(cand_rep.total_base_token_equivalents_bps * base_nano, cand_bps)
        opt_bps_t = tuple((b.boundary_index, b.ttl) for b in opt_policy.breakpoints)
        opt_key = _policy_sort_key(
            opt_replay.total_base_token_equivalents_bps * base_nano, opt_bps_t
        )
        if cand_key < opt_key:
            opt_policy = CachePolicy(
                name="optimal_mixed_ttl", breakpoints=list(cand_pol.breakpoints)
            )
            opt_replay = cand_rep.model_copy(update={"policy": opt_policy})

    # Also ensure best_uniform_5m / best_uniform_1h reflect the cheapest evaluated uniform baselines
    if rep_s5.total_cost_nanodollars < rep_u5.total_cost_nanodollars:
        rep_u5 = rep_s5.model_copy(
            update={
                "policy": CachePolicy(
                    name="best_uniform_5m", breakpoints=list(stable_5m_pol.breakpoints)
                )
            }
        )
    if rep_auto.total_cost_nanodollars < rep_u5.total_cost_nanodollars:
        rep_u5 = rep_auto.model_copy(
            update={
                "policy": CachePolicy(
                    name="best_uniform_5m", breakpoints=list(auto_pol.breakpoints)
                )
            }
        )
    if rep_s1h.total_cost_nanodollars < rep_u1h.total_cost_nanodollars:
        rep_u1h = rep_s1h.model_copy(
            update={
                "policy": CachePolicy(
                    name="best_uniform_1h", breakpoints=list(stable_1h_pol.breakpoints)
                )
            }
        )

    opt_nano = opt_replay.total_cost_nanodollars
    baselines = [
        _make_baseline_row("no_cache", rep_no_cache, opt_nano),
        _make_baseline_row("auto_last_block_5m", rep_auto, opt_nano),
        _make_baseline_row("longest_stable_prefix_5m", rep_s5, opt_nano),
        _make_baseline_row("longest_stable_prefix_1h", rep_s1h, opt_nano),
        _make_baseline_row("best_uniform_5m", rep_u5, opt_nano),
        _make_baseline_row("best_uniform_1h", rep_u1h, opt_nano),
    ]

    no_cache_nano = rep_no_cache.total_cost_nanodollars
    best_uniform_nano = min(rep_u5.total_cost_nanodollars, rep_u1h.total_cost_nanodollars)
    sav_no_cache = (
        float(
            ((Decimal(no_cache_nano - opt_nano) * Decimal(100)) / Decimal(no_cache_nano)).quantize(
                Decimal("0.01"), rounding=ROUND_HALF_UP
            )
        )
        if no_cache_nano > 0
        else 0.0
    )
    sav_uniform = (
        float(
            (
                (Decimal(best_uniform_nano - opt_nano) * Decimal(100)) / Decimal(best_uniform_nano)
            ).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)
        )
        if best_uniform_nano > 0
        else 0.0
    )

    caching_hurts = (
        len(opt_policy.breakpoints) == 0 and rep_auto.total_cost_nanodollars > no_cache_nano
    )
    if caching_hurts:
        notes.append(
            f"Caching INCREASES cost on this workload: auto_last_block_5m (${rep_auto.total_cost_usd}) "
            f"> no_cache (${rep_no_cache.total_cost_usd}). Optimal policy disables caching."
        )

    # Strict certification gate: requires BOTH exact mathematical optimality AND positive calibrated evidence!
    savings_certified = (
        len(requests) > 0
        and opt_status == OptimalityStatus.EXACT_OPTIMAL
        and cal_status == CalibrationStatus.CALIBRATED
        and cal_coverage >= min_calibration_coverage
    )
    if cal_status == CalibrationStatus.DIVERGENT_WITHHELD:
        notes.append(
            "Savings certificate WITHHELD because simulated historical replay diverged from provider-reported usage."
        )
    elif cal_status == CalibrationStatus.UNVERIFIED_NO_USAGE:
        notes.append(
            "Savings certificate UNVERIFIED: trace omitted provider observed_usage fields (mathematical optimality holds under simulator)."
        )
    elif cal_coverage < min_calibration_coverage and len(requests) > 0:
        notes.append(
            f"Savings certificate WITHHELD: observed_usage coverage is {cal_coverage:.1%} (< {min_calibration_coverage:.0%} minimum)."
        )

    duration_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    return OptimizationReport(
        workload_name=workload_name,
        model_id=rule.model_id,
        rulepack_id=pack.rulepack_id,
        rulepack_sha256=pack.sha256,
        optimality_status=opt_status,
        calibration_status=cal_status,
        calibration_coverage_ratio=cal_coverage,
        savings_certified=savings_certified,
        eligible_boundaries=len(eligible),
        policies_evaluated=evaluated,
        optimal_policy=opt_policy,
        optimal_replay=opt_replay,
        baselines=baselines,
        savings_vs_no_cache_pct=sav_no_cache,
        savings_vs_best_uniform_pct=sav_uniform,
        caching_hurts_warning=caching_hurts,
        duration_ms=duration_ms,
        notes=notes,
    )


def format_policy_summary(policy: CachePolicy) -> str:
    if not policy.breakpoints:
        return "disabled (no breakpoints)"
    return ", ".join(
        f"block[{'last' if bp.boundary_index == -1 else bp.boundary_index}]={bp.ttl.value}"
        for bp in policy.breakpoints
    )


def compare_policy_regression(
    requests: list[TraceRequest],
    *,
    model_id: str,
    baseline_policy: CachePolicy,
    candidate_policy: CachePolicy,
    max_regression_pct: float = 0.0,
    rulepack: RulePack | None = None,
) -> tuple[bool, float, ReplayReport, ReplayReport]:
    """Exact rational CI cost-regression gate comparing candidate policy cost against baseline policy."""
    if not requests:
        raise ValueError("Cannot run regression check on an empty trace.")
    base_rep = replay_trace(
        requests, model_id=model_id, policy=baseline_policy, rulepack=rulepack, calibrate=False
    )
    cand_rep = replay_trace(
        requests, model_id=model_id, policy=candidate_policy, rulepack=rulepack, calibrate=False
    )
    base_cost = base_rep.total_cost_nanodollars
    cand_cost = cand_rep.total_cost_nanodollars
    limit_dec = Decimal(str(max_regression_pct))

    if base_cost == 0:
        if cand_cost == 0:
            passed = Decimal(0) <= limit_dec
            return passed, 0.0, base_rep, cand_rep
        return False, float("inf"), base_rep, cand_rep

    exact_delta_pct = (Decimal(cand_cost - base_cost) * Decimal(100)) / Decimal(base_cost)
    passed = exact_delta_pct <= limit_dec
    reg_pct = float(exact_delta_pct.quantize(Decimal("0.01"), rounding=ROUND_HALF_UP))
    return passed, reg_pct, base_rep, cand_rep


__all__ = [
    "compare_policy_regression",
    "enumerate_legal_policies",
    "format_policy_summary",
    "nanodollars_to_usd_str",
    "optimize_exhaustive",
    "optimize_workload",
]
