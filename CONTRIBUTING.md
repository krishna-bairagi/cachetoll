# Contributing to CacheToll

## Development Setup

```bash
uv sync --extra dev
```

## Quality Gates (All Must Pass)

```bash
uv run ruff format --check src tests
uv run ruff check src tests
uv run mypy src
uv run pytest -v
uv run cachetoll bench
```

## Core Invariants

1. **Exact integer/microsecond arithmetic:** Never introduce floating-point rounding drift in billing, TTL boundaries, calibration tolerances, or CI regression checks.
2. **Provider rule packs as versioned data:** Never hardcode model prices or cache minimums in Python source; update versioned rule pack JSON files with absolute-price and threshold tests.
3. **Zero code execution in linter:** `src/cachetoll/lint/` must strictly use `ast.parse` on raw bytes and never import or execute target code.
4. **Zero `pytest` imports in runtime core:** Nothing under `src/cachetoll/` may import `pytest`.
