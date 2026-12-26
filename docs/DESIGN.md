# CacheToll Design Specification

## 1. Exact Integer & Microsecond Accounting

To eliminate IEEE-754 floating-point drift across timestamps, TTL boundaries, and monetary totals:

- **Time:** All request arrival (`timestamp_s`) and write-readiness (`response_ready_s`) timestamps are converted via exact `Decimal` scaling to integer microseconds (`ts_us`, `visible_from_us`).
- **Monetary scale:** Model base rates are stored as integer `base_input_nanodollars_per_token` ($10^{-9}$ USD/token; e.g., `$3.00 / 1M` = `3,000`). Cache multipliers are exact integer basis points (`10_000` = `1.00x`, `12_500` = `1.25x`, `20_000` = `2.00x`, `1_000` = `0.10x`).
- **Workload objective:** Policies are ordered by exact scaled integer cost `total_base_token_equivalents_bps * base_input_nanodollars_per_token` ($10^{-13}$ USD) before any display rounding. Aggregate `total_cost_nanodollars` is derived from aggregate `total_base_token_equivalents_bps` (zero cumulative per-request rounding drift), and `total_cost_usd` renders a lossless decimal string (6 to 9 decimal places).

## 2. Anthropic Prompt-Caching Physics

For each request ordered stably by `(ts_us, input_order)`:

1. **Section hierarchy & isolation:** Blocks follow `tools -> system -> message`. Prefix hashes use length-framed SHA-256 seeded by `(workspace_id, cache_key_salt)` so cross-workspace or `tool_choice`/thinking changes never alias.
2. **Request-specific breakpoint resolution:** Sliding tail (`boundary_index == -1`) walks backward over trailing zero-token blocks to the last non-empty block. Collisions between a fixed breakpoint and `-1` with *conflicting* TTLs raise `PolicyValidationError` (HTTP 400 parity); same-TTL collisions deduplicate cleanly.
3. **20-position inclusive lookback:** From each eligible breakpoint `bp_idx` (meeting `min_cacheable_tokens`), backward lookup probes `pos` from `bp_idx` down to `max(0, bp_idx - lookback_blocks + 1)` (distance `0..19` inclusive; distance `>= 20` misses).
4. **Mixed-TTL hit qualification:** A cached entry at `pos` is eligible to hit only if its TTL satisfies `entry.ttl_us >= max(bp.ttl_us for bp in eligible_bps if bp.idx >= pos)`. A `5m` entry cannot satisfy or precede a missed `1h` breakpoint.
5. **Arrival-anchored TTL & independent visibility:** Writes become visible at `visible_from_us` (`response_ready_s`, or `ts_us + 1` when omitted so simultaneous zero-delta requests never read each other's in-flight writes). Expiry is anchored strictly at request arrival (`ts_us + ttl_us`) on both creation and refresh-on-hit. Expired entries are pruned on lookup.

## 3. Semantics-Preserving Exact Mixed-TTL Compiler

CacheToll modifies **only** `cache_control` breakpoint positions and TTLs. Over $n$ eligible boundaries and up to $K$ breakpoints, the structurally legal monotonic policies (`1h` strictly before `5m`) number:

$$N(n, K) = \sum_{k=0}^{\min(K, n)} \binom{n}{k}(k + 1)$$

A single pass evaluates every request-legal policy using `_fast_replay_cost_bps`, tracking optimal mixed, uniform `5m`, and uniform `1h` simultaneously with deterministic tie-breaking `(cost_scaled, len(bps), indices, ttl_order)`. An explicit runtime assertion verifies exact parity between `_fast_replay_cost_bps` and full `replay_trace`. In `BOUNDED_BEST` mode ($n > \text{max\_exact\_boundaries}$), candidates are ranked by physically realizable TTL-aware reuse, and all evaluated legal baselines participate in incumbent selection so the reported policy is never worse than any baseline.

## 4. Calibration & Certification Contract

`optimize_workload` evaluates historical accuracy via `replay_observed_trace` (using each request's own `explicit_ttl` markers) and marks counterfactual candidate replays `CalibrationStatus.COUNTERFACTUAL`. `savings_certified` is `True` **only** when:

- `len(requests) > 0`
- `optimality_status == EXACT_OPTIMAL`
- `calibration_status == CALIBRATED` (exact unrounded `Decimal` error `<= tolerance`, zero-observed vs nonzero-simulated fails, TTL-specific `ephemeral_5m`/`1h` checked when present)
- `calibration_coverage_ratio >= min_calibration_coverage` (default `0.50`)

## 5. Non-Executing AST Linter

`cachetoll lint` parses raw file bytes via `ast.parse` only. It tracks lexical import aliases, local rebinding/shadowing, compound control-flow branches (`if`/`for`/`while`/`with`/`try`/`match`), taint killing on clean reassignment, determinism-preserving wrappers (`sorted`, `len`, membership tests), API call sinks (`messages.create`/`stream`/`count_tokens`), and final uncached user message position awareness. Files that cannot be read or parsed emit explicit `UNKNOWN` findings rather than silently passing.
