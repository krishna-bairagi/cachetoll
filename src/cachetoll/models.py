"""Strictly typed models for traces, versioned rule packs, exact integer billing, optimization, and AST lint."""

from __future__ import annotations

import math
from enum import StrEnum
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, model_validator

_SECTION_RANK: dict[str, int] = {"tools": 0, "system": 1, "message": 2}


class TTLTier(StrEnum):
    """Supported prompt-cache lifetime tiers (ordered longest -> shortest for monotonic placement)."""

    NONE = "none"
    TTL_5M = "5m"
    TTL_1H = "1h"

    @property
    def seconds(self) -> int:
        if self == TTLTier.TTL_1H:
            return 3600
        if self == TTLTier.TTL_5M:
            return 300
        return 0


class CalibrationStatus(StrEnum):
    """Explicit ground-truth calibration state comparing simulated vs provider-reported usage."""

    CALIBRATED = "calibrated"  # Simulated tokens match provider-reported usage within tolerance
    UNVERIFIED_NO_USAGE = "unverified_no_usage"  # Trace omitted positive observed usage fields
    DIVERGENT_WITHHELD = (
        "divergent_withheld"  # Divergence exceeded tolerance -> savings certificate withheld
    )
    COUNTERFACTUAL = (
        "counterfactual"  # Hypothetical policy replay (not compared to historical usage)
    )


class OptimalityStatus(StrEnum):
    """Explicit solver guarantee level."""

    EXACT_OPTIMAL = (
        "exact_optimal"  # Proven globally optimal over all legal monotonic mixed-TTL policies
    )
    BOUNDED_BEST = (
        "bounded_best"  # Best found within bounded candidate cap (unknown optimality gap)
    )
    UNSUPPORTED_MODEL = "unsupported_model"  # Model not present in pinned rule pack


class LintTier(StrEnum):
    """One-sided tiered AST taint confidence (never falsely marks opaque dynamic code as clean)."""

    BUSTS = "busts"  # High-precision proven volatile source inside cached prompt prefix
    MAYBE = "maybe"  # Indirect/probable cache instability (e.g., json.dumps without sort_keys)
    UNKNOWN = "unknown"  # Dynamic/external prompt construction that static AST cannot prove stable


class ModelCacheRule(BaseModel):
    """Versioned cache semantics and exact integer pricing for one model.

    Monetary units: ``base_input_nanodollars_per_token`` = nano-dollars per token
    (e.g. $3.00 / 1M tokens == 3,000 nano-dollars per token). Multipliers are exact basis points
    (``10_000`` = 1.00x, ``12_500`` = 1.25x, ``20_000`` = 2.00x, ``1_000`` = 0.10x).
    """

    model_config = ConfigDict(allow_inf_nan=False)

    model_id: str = Field(min_length=1)
    provider: str = Field(min_length=1)
    min_cacheable_tokens: int = Field(ge=1)
    max_breakpoints: int = Field(default=4, ge=0)
    lookback_blocks: int = Field(default=20, ge=1)
    base_input_nanodollars_per_token: int = Field(ge=0)
    write_5m_bps: int = Field(default=12_500, ge=0)
    write_1h_bps: int = Field(default=20_000, ge=0)
    read_bps: int = Field(default=1_000, ge=0)
    ttl_5m_seconds: int = Field(default=300, ge=1)
    ttl_1h_seconds: int = Field(default=3600, ge=1)

    @model_validator(mode="after")
    def _validate_ttl_order(self) -> ModelCacheRule:
        if self.ttl_1h_seconds < self.ttl_5m_seconds:
            raise ValueError(
                f"ttl_1h_seconds ({self.ttl_1h_seconds}) must be >= ttl_5m_seconds ({self.ttl_5m_seconds})."
            )
        return self


class RulePack(BaseModel):
    """Versioned, SHA-256-identified provider rule pack (data, not hardcoded logic)."""

    model_config = ConfigDict(allow_inf_nan=False)

    rulepack_id: str = Field(min_length=1)
    effective_date: str = Field(min_length=1)
    source_url: str = Field(min_length=1)
    sha256: str = ""
    models: dict[str, ModelCacheRule]

    @model_validator(mode="after")
    def _validate_model_keys(self) -> RulePack:
        for key, rule in self.models.items():
            if key != rule.model_id:
                raise ValueError(
                    f"RulePack key {key!r} does not match nested model_id {rule.model_id!r}."
                )
        return self


class PromptBlock(BaseModel):
    """One ordered cacheable boundary block in an LLM request (tools -> system -> message)."""

    model_config = ConfigDict(allow_inf_nan=False)

    block_id: str
    section: str = "message"  # "tools" | "system" | "message"
    content_hash: str
    tokens: int = Field(ge=0)
    explicit_ttl: TTLTier = TTLTier.NONE


class ObservedUsage(BaseModel):
    """Provider-reported token usage fields for ground-truth calibration."""

    model_config = ConfigDict(allow_inf_nan=False)

    input_tokens: int = Field(ge=0)
    cache_creation_input_tokens: int = Field(default=0, ge=0)
    cache_read_input_tokens: int = Field(default=0, ge=0)
    ephemeral_5m_input_tokens: int | None = Field(default=None, ge=0)
    ephemeral_1h_input_tokens: int | None = Field(default=None, ge=0)


class TraceRequest(BaseModel):
    """Single recorded LLM request with exact arrival time, write-visibility time, and ordered blocks."""

    model_config = ConfigDict(allow_inf_nan=False)

    request_id: str
    timestamp_s: float = Field(ge=0.0)
    response_ready_s: float | None = None  # When cache writes become visible to concurrent requests
    workspace_id: str | None = (
        None  # Cache isolation scope (Anthropic per-workspace cache isolation)
    )
    cache_key_salt: str | None = (
        None  # Optional invalidation key (tool_choice, thinking, images, etc.)
    )
    blocks: list[PromptBlock]
    observed_usage: ObservedUsage | None = None

    @model_validator(mode="after")
    def _validate_request_physics(self) -> TraceRequest:
        if not math.isfinite(self.timestamp_s) or self.timestamp_s < 0.0:
            raise ValueError(f"timestamp_s must be finite and >= 0.0; got {self.timestamp_s!r}.")
        if self.response_ready_s is not None:
            if not math.isfinite(self.response_ready_s):
                raise ValueError(f"response_ready_s must be finite; got {self.response_ready_s!r}.")
            if self.response_ready_s < self.timestamp_s:
                raise ValueError(
                    f"response_ready_s ({self.response_ready_s}) cannot precede timestamp_s ({self.timestamp_s})."
                )
        max_rank = -1
        for blk in self.blocks:
            rank = _SECTION_RANK.get(blk.section)
            if rank is not None:
                if rank < max_rank:
                    raise ValueError(
                        f"Block {blk.block_id!r} has section {blk.section!r} after a later section; "
                        "Anthropic cache prefixes require tools -> system -> message order."
                    )
                max_rank = rank
        return self


class BreakpointAssignment(BaseModel):
    """One breakpoint placement on a logical boundary index (``-1`` = sliding last block)."""

    boundary_index: int = Field(ge=-1)
    ttl: TTLTier


class CachePolicy(BaseModel):
    """Complete mixed-TTL breakpoint policy (preserves prompt semantics by construction!)."""

    name: str
    breakpoints: list[BreakpointAssignment] = Field(default_factory=list)


class RequestReplayOutcome(BaseModel):
    """Per-request exact token & cost breakdown under a policy."""

    request_id: str
    total_tokens: int
    uncached_tokens: int
    write_5m_tokens: int
    write_1h_tokens: int
    read_tokens: int
    base_token_equivalents_bps: int  # Exact integer sum of (tokens * rate_bps)
    cost_nanodollars: int
    cache_hit: bool
    concurrent_in_flight_miss: bool = False
    first_divergence_block: int | None = None
    observed_mismatch_tokens: int | None = None


class ReplayReport(BaseModel):
    """Full workload replay result with exact integer/Decimal billing and calibration audit."""

    model_id: str
    rulepack_id: str
    rulepack_sha256: str
    policy: CachePolicy
    request_count: int
    total_input_tokens: int
    total_uncached_tokens: int
    total_write_5m_tokens: int
    total_write_1h_tokens: int
    total_read_tokens: int
    cache_hit_rate: float
    concurrent_in_flight_misses: int
    total_base_token_equivalents_bps: int
    total_base_token_equivalents: float
    total_cost_usd: str  # Exact lossless Decimal string (zero rounding drift!)
    total_cost_nanodollars: int
    calibration_status: CalibrationStatus
    calibration_coverage_ratio: float = 0.0
    calibration_max_error_pct: float | None = None
    calibration_notes: list[str] = Field(default_factory=list)
    per_request: list[RequestReplayOutcome] = Field(default_factory=list)


class BaselineComparison(BaseModel):
    """Comparison row between a baseline strategy and the selected optimal/incumbent policy."""

    strategy_name: str
    policy: CachePolicy
    total_cost_usd: str
    total_cost_nanodollars: int
    total_base_token_equivalents: float
    cache_hit_rate: float
    delta_vs_optimal_pct: (
        float  # Signed: positive = baseline is more expensive than selected policy
    )


class OptimizationReport(BaseModel):
    """Complete optimization report comparing optimal mixed-TTL policy against all baselines."""

    workload_name: str
    model_id: str
    rulepack_id: str
    rulepack_sha256: str
    optimality_status: OptimalityStatus
    calibration_status: CalibrationStatus
    calibration_coverage_ratio: float = 0.0
    savings_certified: bool
    eligible_boundaries: int
    policies_evaluated: int
    optimal_policy: CachePolicy
    optimal_replay: ReplayReport
    baselines: list[BaselineComparison] = Field(default_factory=list)
    savings_vs_no_cache_pct: float
    savings_vs_best_uniform_pct: float
    caching_hurts_warning: bool = False
    duration_ms: float = 0.0
    notes: list[str] = Field(default_factory=list)


class LintFinding(BaseModel):
    """One tiered finding from non-executing Python AST prompt-cache taint linting."""

    file_path: str
    line: int
    col: int  # 0-based Unicode character column
    tier: LintTier
    rule_id: str
    summary: str
    source_snippet: str = ""
    recommendation: str = ""


class LintReport(BaseModel):
    """Aggregated Python AST cache-buster lint report."""

    files_scanned: int
    busts_count: int
    maybe_count: int
    unknown_count: int
    findings: list[LintFinding] = Field(default_factory=list)
    duration_ms: float = 0.0


class BenchCaseResult(BaseModel):
    """Single calibrated case result inside CacheTollBench."""

    case_id: str
    category: str
    passed: bool
    details: str
    duration_ms: float = 0.0


class BenchSummary(BaseModel):
    """Complete CacheTollBench summary."""

    total_cases: int
    passed_cases: int
    failed_cases: int
    accuracy: float
    total_duration_ms: float
    cases: list[BenchCaseResult] = Field(default_factory=list)
    extra: dict[str, Any] = Field(default_factory=dict)
