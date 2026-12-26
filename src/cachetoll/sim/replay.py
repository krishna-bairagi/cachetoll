"""Faithful offline Anthropic prompt-caching replay engine with exact integer/Decimal accounting.

Models:
  - Up to ``max_breakpoints`` (4) breakpoints with monotonic mixed-TTL ordering (``1h`` before ``5m``)
  - Per-model ``min_cacheable_tokens`` threshold gate (e.g., 1024 Sonnet, 4096 Opus/Haiku 4.5)
  - Exact ``lookback_blocks`` (20-position inclusive window: breakpoint + 19 preceding blocks; distance >= 20 misses)
  - Arrival-anchored TTL expiry (``timestamp_s + ttl``) and arrival-anchored refresh-on-hit in exact integer microseconds
  - Independent concurrent in-flight write visibility (``timestamp_s >= response_ready_s``) + partial in-flight tracking
  - Anthropic mixed-TTL hit qualification (a ``5m`` entry cannot satisfy or precede a missed ``1h`` breakpoint)
  - Request-specific sliding last-block (``-1``) collision legality & trailing empty-block walkback
  - Per-workspace / cache-salt isolation with length-prefixed SHA-256 framing
  - Exact scaled-integer billing (zero float drift) & per-request observed-policy calibration
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Sequence
from dataclasses import dataclass
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path

from cachetoll.models import (
    BreakpointAssignment,
    CachePolicy,
    CalibrationStatus,
    ModelCacheRule,
    ReplayReport,
    RequestReplayOutcome,
    RulePack,
    TraceRequest,
    TTLTier,
)
from cachetoll.rules.loader import get_model_rule


class PolicyValidationError(ValueError):
    """Raised when a cache policy violates provider rules (e.g., >4 slots, 5m before 1h, or TTL collision)."""


@dataclass
class _CacheEntry:
    ttl_us: int
    visible_from_us: int
    expires_at_us: int


def sec_to_us(seconds: float) -> int:
    """Convert non-negative finite seconds to exact integer microseconds (zero binary float drift)."""
    return int(
        (Decimal(str(seconds)) * Decimal(1_000_000)).to_integral_value(rounding=ROUND_HALF_UP)
    )


def nanodollars_to_usd_str(nanodollars: int) -> str:
    """Format exact integer nano-dollars into a lossless USD string (at least 6 decimals, up to 9)."""
    sign = "-" if nanodollars < 0 else ""
    abs_nd = abs(nanodollars)
    whole, frac = divmod(abs_nd, 1_000_000_000)
    frac_str = f"{frac:09d}"
    trimmed = frac_str.rstrip("0")
    if len(trimmed) < 6:
        trimmed = frac_str[:6]
    return f"{sign}{whole}.{trimmed}"


def validate_policy(policy: CachePolicy, rule: ModelCacheRule) -> None:
    """Validate structural legality: breakpoint count, ordering, and monotonic TTL rules."""
    active = [bp for bp in policy.breakpoints if bp.ttl != TTLTier.NONE]
    if len(active) > rule.max_breakpoints:
        raise PolicyValidationError(
            f"Policy {policy.name!r} uses {len(active)} breakpoints, exceeding "
            f"model limit {rule.max_breakpoints}."
        )
    prev_idx = -1
    saw_last_block = False
    saw_short_ttl = False
    for bp in active:
        if bp.boundary_index < -1:
            raise PolicyValidationError(
                f"Invalid boundary_index {bp.boundary_index}; must be >= 0 or -1 (last block)."
            )
        if bp.boundary_index == -1:
            if saw_last_block:
                raise PolicyValidationError(
                    f"Policy {policy.name!r} specifies duplicate last-block (-1) breakpoints."
                )
            saw_last_block = True
        else:
            if saw_last_block:
                raise PolicyValidationError(
                    f"Policy {policy.name!r} places fixed boundary {bp.boundary_index} after last-block (-1)."
                )
            if bp.boundary_index <= prev_idx:
                raise PolicyValidationError(
                    f"Breakpoints must have strictly increasing boundary_index; got {bp.boundary_index} after {prev_idx}."
                )
            prev_idx = bp.boundary_index
        if bp.ttl == TTLTier.TTL_5M:
            saw_short_ttl = True
        elif bp.ttl == TTLTier.TTL_1H and saw_short_ttl:
            raise PolicyValidationError(
                f"Policy {policy.name!r} violates monotonic TTL order: 1h breakpoint at index "
                f"{bp.boundary_index} cannot follow a 5m breakpoint."
            )


def resolve_request_breakpoints(
    active_bps: Sequence[tuple[int, TTLTier]],
    block_tokens: list[int],
    cum: list[int],
    rule: ModelCacheRule,
    *,
    policy_name: str = "policy",
) -> list[tuple[int, TTLTier]]:
    """Resolve breakpoints onto one concrete request shape, enforcing request-specific legality.

    - Sliding ``-1`` walks backward from the tail to the last non-empty block (``tokens > 0``).
    - Colliding fixed + sliding breakpoints with **different** TTLs raise ``PolicyValidationError``
      (Anthropic returns HTTP 400); matching TTLs deduplicate cleanly.
    - Returns realized breakpoints meeting ``rule.min_cacheable_tokens`` in ascending block order.
    """
    n_blocks = len(block_tokens)
    if n_blocks == 0 or not active_bps:
        return []

    # Last non-empty block index for sliding automatic tail (-1)
    last_nonempty = -1
    for i in range(n_blocks - 1, -1, -1):
        if block_tokens[i] > 0:
            last_nonempty = i
            break

    resolved_map: dict[int, TTLTier] = {}
    ordered_indices: list[int] = []
    for raw_idx, tier in active_bps:
        if raw_idx == -1:
            r_idx = last_nonempty
            if r_idx < 0:
                continue
        else:
            r_idx = raw_idx
            if r_idx >= n_blocks:
                continue

        if r_idx in resolved_map:
            existing = resolved_map[r_idx]
            if existing != tier:
                raise PolicyValidationError(
                    f"Policy {policy_name!r} has conflicting TTLs ({existing.value} vs {tier.value}) "
                    f"colliding at block[{r_idx}] on a {n_blocks}-block request."
                )
            continue
        resolved_map[r_idx] = tier
        ordered_indices.append(r_idx)

    # Verify realized order & monotonic TTL across realized indices
    ordered_indices.sort()
    saw_short = False
    for r_idx in ordered_indices:
        t = resolved_map[r_idx]
        if t == TTLTier.TTL_5M:
            saw_short = True
        elif t == TTLTier.TTL_1H and saw_short:
            raise PolicyValidationError(
                f"Policy {policy_name!r} violates monotonic TTL order on realized request at block[{r_idx}]."
            )

    return [
        (r_idx, resolved_map[r_idx])
        for r_idx in ordered_indices
        if cum[r_idx] >= rule.min_cacheable_tokens
    ]


def _compute_prefix_hashes_and_cum_tokens(
    req: TraceRequest,
) -> tuple[list[str], list[int], list[int]]:
    """Compute length-framed SHA-256 prefix hashes (isolated by workspace/salt), cumulative & block tokens."""
    hashes: list[str] = []
    cum: list[int] = []
    toks: list[int] = []
    running_h = hashlib.sha256()
    ws = req.workspace_id or ""
    salt = req.cache_key_salt or ""
    running_h.update(f"w:{len(ws)}:{ws}|s:{len(salt)}:{salt}|".encode())
    total_tok = 0
    for blk in req.blocks:
        running_h.update(
            f"{len(blk.section)}:{blk.section}|{len(blk.content_hash)}:{blk.content_hash}|{blk.tokens}|".encode()
        )
        hashes.append(running_h.hexdigest()[:24])
        total_tok += blk.tokens
        cum.append(total_tok)
        toks.append(blk.tokens)
    return hashes, cum, toks


def extract_observed_policy(requests: list[TraceRequest], *, name: str = "observed") -> CachePolicy:
    """Extract a static ``CachePolicy`` if all requests share consistent ``explicit_ttl`` markers.

    Raises ``PolicyValidationError`` if requests have conflicting explicit marker layouts across the trace.
    For historical calibration across variable/shifting markers, use ``replay_observed_trace()``.
    """
    first_bps: list[tuple[int, TTLTier]] | None = None
    for req in requests:
        bps: list[tuple[int, TTLTier]] = [
            (i, b.explicit_ttl) for i, b in enumerate(req.blocks) if b.explicit_ttl != TTLTier.NONE
        ]
        if first_bps is None:
            first_bps = bps
        elif bps != first_bps:
            raise PolicyValidationError(
                f"Inconsistent explicit_ttl markers across trace (e.g., request {req.request_id!r}); "
                "use replay_observed_trace() for per-request historical replay."
            )
    if not first_bps:
        return CachePolicy(name=name, breakpoints=[])
    return CachePolicy(
        name=name,
        breakpoints=[BreakpointAssignment(boundary_index=i, ttl=t) for i, t in first_bps],
    )


def load_trace_jsonl(path: Path) -> list[TraceRequest]:
    """Load a JSONL trace of ``TraceRequest`` records (BOM-safe, U+2028/U+2029-safe)."""
    text = path.read_text(encoding="utf-8-sig")
    requests: list[TraceRequest] = []
    for line_no, raw in enumerate(text.split("\n"), 1):
        stripped = raw.strip()
        if not stripped:
            continue
        try:
            obj = json.loads(stripped)
            requests.append(TraceRequest.model_validate(obj))
        except (json.JSONDecodeError, ValueError) as exc:
            raise ValueError(f"Invalid trace record at {path}:{line_no}: {exc}") from exc
    return requests


def _replay_core(
    requests: list[TraceRequest],
    *,
    pack: RulePack,
    rule: ModelCacheRule,
    static_policy: CachePolicy | None,
    use_per_request_markers: bool,
    calibrate: bool,
    calibration_tolerance_pct: float,
) -> ReplayReport:
    if static_policy is not None:
        validate_policy(static_policy, rule)
        static_active: list[tuple[int, TTLTier]] = [
            (bp.boundary_index, bp.ttl)
            for bp in static_policy.breakpoints
            if bp.ttl != TTLTier.NONE
        ]
        report_policy = static_policy
    else:
        static_active = []
        report_policy = CachePolicy(name="observed_per_request", breakpoints=[])

    ordered = sorted(enumerate(requests), key=lambda kv: (sec_to_us(kv[1].timestamp_s), kv[0]))
    ttl_5m_us = rule.ttl_5m_seconds * 1_000_000
    ttl_1h_us = rule.ttl_1h_seconds * 1_000_000

    cache_table: dict[str, list[_CacheEntry]] = {}
    per_req: list[RequestReplayOutcome] = []
    tot_in = 0
    tot_uncached = 0
    tot_w5 = 0
    tot_w1h = 0
    tot_read = 0
    tot_bps = 0
    hits = 0
    in_flight_misses = 0

    prev_hashes: list[str] | None = None
    cal_observed_total = 0
    cal_abs_error_total = 0
    cal_max_err_exact: Decimal | None = None
    cal_notes: list[str] = []
    cal_positive_samples = 0
    cal_divergent_any = False
    tol_dec = Decimal(str(calibration_tolerance_pct))

    for _, req in ordered:
        n_blocks = len(req.blocks)
        hashes, cum, toks = _compute_prefix_hashes_and_cum_tokens(req)
        req_total_tokens = cum[-1] if cum else 0
        ts_us = sec_to_us(req.timestamp_s)
        if req.response_ready_s is not None:
            visible_from_us = sec_to_us(req.response_ready_s)
        else:
            # Instantaneous serial completion without allowing zero-delta simultaneous requests to hit
            visible_from_us = ts_us + 1

        # First-divergence attribution vs previous request
        first_div: int | None = None
        if prev_hashes is not None:
            limit = min(len(prev_hashes), n_blocks)
            for idx in range(limit):
                if hashes[idx] != prev_hashes[idx]:
                    first_div = idx
                    break
            if first_div is None and len(prev_hashes) != n_blocks:
                first_div = limit
        prev_hashes = hashes

        # Resolve per-request breakpoints
        if use_per_request_markers:
            req_markers = [
                (i, b.explicit_ttl)
                for i, b in enumerate(req.blocks)
                if b.explicit_ttl != TTLTier.NONE
            ]
            tmp_pol = CachePolicy(
                name=f"observed:{req.request_id}",
                breakpoints=[BreakpointAssignment(boundary_index=i, ttl=t) for i, t in req_markers],
            )
            validate_policy(tmp_pol, rule)
            eligible_bps = resolve_request_breakpoints(
                req_markers, toks, cum, rule, policy_name=tmp_pol.name
            )
        else:
            eligible_bps = resolve_request_breakpoints(
                static_active, toks, cum, rule, policy_name=report_policy.name
            )

        # Precompute required minimum TTL at every candidate position (Anthropic mixed-TTL rule:
        # a 5m cached prefix CANNOT be read if a >= pos breakpoint requests 1h!)
        eligible_with_ttl_us = [
            (bp_idx, ttl_1h_us if tier == TTLTier.TTL_1H else ttl_5m_us, tier)
            for bp_idx, tier in eligible_bps
        ]

        # 1. Exact backward prefix lookup within inclusive `lookback_blocks` window (bp_idx .. bp_idx - lookback + 1)
        best_hit_idx = -1
        best_hit_entry: _CacheEntry | None = None
        in_flight_positions: set[int] = set()

        for bp_idx, _, _ in reversed(eligible_with_ttl_us):
            lo_lookback = max(0, bp_idx - rule.lookback_blocks + 1)
            for pos in range(bp_idx, lo_lookback - 1, -1):
                if cum[pos] < rule.min_cacheable_tokens or pos <= best_hit_idx:
                    break
                entries = cache_table.get(hashes[pos])
                if not entries:
                    continue
                # Prune expired entries in-place (prevents O(N^2) blowup on long traces)
                live_entries = [e for e in entries if ts_us < e.expires_at_us]
                if len(live_entries) != len(entries):
                    if live_entries:
                        cache_table[hashes[pos]] = live_entries
                    else:
                        del cache_table[hashes[pos]]
                        continue

                # Minimum TTL required at `pos` under mixed-TTL rules
                min_req_ttl = 0
                for other_idx, other_ttl_us, _ in eligible_with_ttl_us:
                    if other_idx >= pos and other_ttl_us > min_req_ttl:
                        min_req_ttl = other_ttl_us

                live_visible = [
                    e
                    for e in live_entries
                    if e.visible_from_us <= ts_us and e.ttl_us >= min_req_ttl
                ]
                if live_visible:
                    chosen = max(live_visible, key=lambda e: (e.expires_at_us, e.ttl_us))
                    best_hit_idx = pos
                    best_hit_entry = chosen
                    break
                if any(ts_us < e.visible_from_us and e.ttl_us >= min_req_ttl for e in live_entries):
                    in_flight_positions.add(pos)

        # Refresh TTL on hit — anchored strictly at request arrival `ts_us` (Anthropic FAQ)
        if best_hit_idx >= 0 and best_hit_entry is not None:
            best_hit_entry.expires_at_us = max(
                best_hit_entry.expires_at_us, ts_us + best_hit_entry.ttl_us
            )
            read_tokens = cum[best_hit_idx]
            hit_flag = True
            hits += 1
        else:
            read_tokens = 0
            hit_flag = False

        # Partial or full concurrent in-flight miss: any in-flight prefix strictly deeper than best_hit_idx
        has_in_flight_miss = any(p > best_hit_idx for p in in_flight_positions)
        if has_in_flight_miss:
            in_flight_misses += 1

        # 2. Incremental writes for every eligible breakpoint strictly after best_hit_idx
        write_5m = 0
        write_1h = 0
        written_up_to_tokens = read_tokens

        for bp_idx, ttl_us, tier in eligible_with_ttl_us:
            if bp_idx <= best_hit_idx:
                continue
            delta = cum[bp_idx] - written_up_to_tokens
            if delta > 0:
                if tier == TTLTier.TTL_1H:
                    write_1h += delta
                else:
                    write_5m += delta
                written_up_to_tokens = cum[bp_idx]
                cache_table.setdefault(hashes[bp_idx], []).append(
                    _CacheEntry(
                        ttl_us=ttl_us,
                        visible_from_us=visible_from_us,
                        expires_at_us=ts_us + ttl_us,  # Arrival-anchored expiry!
                    )
                )

        uncached = max(0, req_total_tokens - written_up_to_tokens)

        # 3. Exact scaled-integer billing
        req_bps = (
            uncached * 10_000
            + write_5m * rule.write_5m_bps
            + write_1h * rule.write_1h_bps
            + read_tokens * rule.read_bps
        )
        req_nano = (req_bps * rule.base_input_nanodollars_per_token + 5_000) // 10_000

        tot_in += req_total_tokens
        tot_uncached += uncached
        tot_w5 += write_5m
        tot_w1h += write_1h
        tot_read += read_tokens
        tot_bps += req_bps

        # 4. Exact ground-truth calibration (only when calibrate=True)
        obs_mismatch: int | None = None
        if calibrate and req.observed_usage is not None:
            obs = req.observed_usage
            sim_create = write_5m + write_1h
            err = (
                abs(uncached - obs.input_tokens)
                + abs(sim_create - obs.cache_creation_input_tokens)
                + abs(read_tokens - obs.cache_read_input_tokens)
            )
            if obs.ephemeral_5m_input_tokens is not None:
                err += abs(write_5m - obs.ephemeral_5m_input_tokens)
            if obs.ephemeral_1h_input_tokens is not None:
                err += abs(write_1h - obs.ephemeral_1h_input_tokens)

            obs_tot = (
                obs.input_tokens + obs.cache_creation_input_tokens + obs.cache_read_input_tokens
            )
            obs_mismatch = err
            if obs_tot == 0:
                if err > 0 or req_total_tokens > 0:
                    cal_divergent_any = True
                    cal_max_err_exact = Decimal(100)
                    cal_notes.append(
                        f"Request {req.request_id}: observed_usage sums to 0 tokens while simulated "
                        f"total is {req_total_tokens} tokens (100.0% mismatch)."
                    )
                # Zero-observed / zero-simulated gives no positive calibration evidence
            else:
                cal_positive_samples += 1
                cal_observed_total += obs_tot
                cal_abs_error_total += err
                req_err_exact = (Decimal(err) * Decimal(100)) / Decimal(obs_tot)
                if cal_max_err_exact is None or req_err_exact > cal_max_err_exact:
                    cal_max_err_exact = req_err_exact
                if req_err_exact > tol_dec:
                    cal_divergent_any = True
                    cal_notes.append(
                        f"Request {req.request_id}: simulated (in={uncached}, w5m={write_5m}, w1h={write_1h}, "
                        f"read={read_tokens}) vs observed (in={obs.input_tokens}, "
                        f"create={obs.cache_creation_input_tokens}, read={obs.cache_read_input_tokens}) — "
                        f"{req_err_exact:.2f}% mismatch."
                    )

        per_req.append(
            RequestReplayOutcome(
                request_id=req.request_id,
                total_tokens=req_total_tokens,
                uncached_tokens=uncached,
                write_5m_tokens=write_5m,
                write_1h_tokens=write_1h,
                read_tokens=read_tokens,
                base_token_equivalents_bps=req_bps,
                cost_nanodollars=req_nano,
                cache_hit=hit_flag,
                concurrent_in_flight_miss=has_in_flight_miss,
                first_divergence_block=first_div,
                observed_mismatch_tokens=obs_mismatch,
            )
        )

    # Aggregate total nanodollars computed directly from exact aggregate tot_bps (zero cumulative rounding drift!)
    tot_nano = (tot_bps * rule.base_input_nanodollars_per_token + 5_000) // 10_000

    # Calibration verdict
    coverage = round(cal_positive_samples / len(ordered), 4) if ordered else 0.0
    if not calibrate:
        cal_status = CalibrationStatus.COUNTERFACTUAL
    elif cal_divergent_any:
        cal_status = CalibrationStatus.DIVERGENT_WITHHELD
    elif cal_positive_samples == 0:
        cal_status = CalibrationStatus.UNVERIFIED_NO_USAGE
    else:
        overall_err_exact = (Decimal(cal_abs_error_total) * Decimal(100)) / Decimal(
            cal_observed_total
        )
        if overall_err_exact <= tol_dec and (
            cal_max_err_exact is None or cal_max_err_exact <= tol_dec
        ):
            cal_status = CalibrationStatus.CALIBRATED
        else:
            cal_status = CalibrationStatus.DIVERGENT_WITHHELD

    cal_max_display = (
        float(cal_max_err_exact.quantize(Decimal("0.01"), rounding=ROUND_HALF_UP))
        if cal_max_err_exact is not None
        else None
    )
    hit_rate = round(hits / max(1, len(ordered)), 4)
    return ReplayReport(
        model_id=rule.model_id,
        rulepack_id=pack.rulepack_id,
        rulepack_sha256=pack.sha256,
        policy=report_policy,
        request_count=len(ordered),
        total_input_tokens=tot_in,
        total_uncached_tokens=tot_uncached,
        total_write_5m_tokens=tot_w5,
        total_write_1h_tokens=tot_w1h,
        total_read_tokens=tot_read,
        cache_hit_rate=hit_rate,
        concurrent_in_flight_misses=in_flight_misses,
        total_base_token_equivalents_bps=tot_bps,
        total_base_token_equivalents=round(tot_bps / 10_000.0, 4),
        total_cost_usd=nanodollars_to_usd_str(tot_nano),
        total_cost_nanodollars=tot_nano,
        calibration_status=cal_status,
        calibration_coverage_ratio=coverage,
        calibration_max_error_pct=cal_max_display,
        calibration_notes=cal_notes[:5],
        per_request=per_req,
    )


def replay_trace(
    requests: list[TraceRequest],
    *,
    model_id: str,
    policy: CachePolicy,
    rulepack: RulePack | None = None,
    calibration_tolerance_pct: float = 5.0,
    calibrate: bool = True,
) -> ReplayReport:
    """Replay ``requests`` under ``policy`` using exact Anthropic cache physics & scaled integer billing."""
    pack, rule = get_model_rule(model_id, rulepack=rulepack)
    return _replay_core(
        requests,
        pack=pack,
        rule=rule,
        static_policy=policy,
        use_per_request_markers=False,
        calibrate=calibrate,
        calibration_tolerance_pct=calibration_tolerance_pct,
    )


def replay_observed_trace(
    requests: list[TraceRequest],
    *,
    model_id: str,
    rulepack: RulePack | None = None,
    calibration_tolerance_pct: float = 5.0,
) -> ReplayReport:
    """Replay ``requests`` using each request's own recorded ``explicit_ttl`` markers for calibration."""
    pack, rule = get_model_rule(model_id, rulepack=rulepack)
    return _replay_core(
        requests,
        pack=pack,
        rule=rule,
        static_policy=None,
        use_per_request_markers=True,
        calibrate=True,
        calibration_tolerance_pct=calibration_tolerance_pct,
    )
