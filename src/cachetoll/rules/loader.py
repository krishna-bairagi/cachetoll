"""Versioned rule-pack loader with SHA-256 verification, duplicate-key/NaN guards, and caching."""

from __future__ import annotations

import functools
import hashlib
import importlib.resources
import json
from pathlib import Path
from typing import Any

from cachetoll.models import ModelCacheRule, RulePack

_DEFAULT_PACK_NAME = "anthropic_2026_01.json"


class UnsupportedModelError(LookupError):
    """Raised when a model is absent from the pinned rule pack (never silently defaults!)."""


def _strict_object_pairs_hook(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for k, v in pairs:
        if k in out:
            raise ValueError(f"Duplicate JSON key {k!r} in rule pack.")
        out[k] = v
    return out


def _reject_nonfinite_constant(token: str) -> Any:
    raise ValueError(f"Non-finite JSON constant {token!r} is not allowed in rule pack.")


def _parse_rulepack_bytes(raw_bytes: bytes, *, expected_sha256: str | None = None) -> RulePack:
    full_digest = hashlib.sha256(raw_bytes).hexdigest()
    short_digest = full_digest[:16]
    if expected_sha256 is not None:
        exp = expected_sha256.strip().lower()
        if not exp or (full_digest != exp and not full_digest.startswith(exp)):
            raise ValueError(
                f"Rule pack SHA-256 mismatch: expected {expected_sha256!r}, got {full_digest!r}."
            )
    data = json.loads(
        raw_bytes.decode("utf-8"),
        object_pairs_hook=_strict_object_pairs_hook,
        parse_constant=_reject_nonfinite_constant,
    )
    if not isinstance(data, dict):
        raise ValueError("Rule pack root must be a JSON object.")
    data["sha256"] = short_digest
    return RulePack.model_validate(data)


def load_rulepack_from_path(path: Path, *, expected_sha256: str | None = None) -> RulePack:
    """Load, strictly parse, and optionally SHA-256-verify a rule pack JSON file."""
    return _parse_rulepack_bytes(path.read_bytes(), expected_sha256=expected_sha256)


@functools.lru_cache(maxsize=1)
def _load_default_rulepack_cached() -> RulePack:
    try:
        pkg_file = importlib.resources.files("cachetoll.rules").joinpath(_DEFAULT_PACK_NAME)
        raw_bytes = pkg_file.read_bytes()
    except (FileNotFoundError, ModuleNotFoundError, TypeError):
        raw_bytes = (Path(__file__).parent / _DEFAULT_PACK_NAME).read_bytes()
    return _parse_rulepack_bytes(raw_bytes)


def load_default_rulepack() -> RulePack:
    """Return a defensive snapshot copy of the bundled versioned rule pack."""
    return _load_default_rulepack_cached().model_copy(deep=True)


def get_model_rule(
    model_id: str, *, rulepack: RulePack | None = None
) -> tuple[RulePack, ModelCacheRule]:
    pack = load_default_rulepack() if rulepack is None else rulepack
    if model_id not in pack.models:
        supported = ", ".join(sorted(pack.models))
        raise UnsupportedModelError(
            f"Model {model_id!r} is not declared in rule pack {pack.rulepack_id!r} "
            f"(sha256={pack.sha256}). Supported models: {supported}"
        )
    return pack, pack.models[model_id]


def list_supported_models(*, rulepack: RulePack | None = None) -> list[ModelCacheRule]:
    pack = load_default_rulepack() if rulepack is None else rulepack
    return [pack.models[k] for k in sorted(pack.models)]
