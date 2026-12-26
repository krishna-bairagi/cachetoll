# CacheToll

**Offline Anthropic prompt-cache simulator, provably optimal mixed-TTL (`1h` + `5m`) breakpoint compiler, and non-executing Python AST cache-buster linter.**

[![CI](https://github.com/krishna-bairagi/cachetoll/actions/workflows/ci.yml/badge.svg)](https://github.com/krishna-bairagi/cachetoll/actions/workflows/ci.yml)
[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue.svg)](https://www.python.org/downloads/)
[![License: Apache-2.0](https://img.shields.io/badge/License-Apache_2.0-green.svg)](LICENSE)

> **Zero LLM calls. Exact integer microsecond & nano-dollar arithmetic. Semantics-preserving by construction.**

---

## Why CacheToll Exists

Prompt caching is now one of the largest cost levers in production LLM agents — and one of the easiest to misconfigure silently:

- **Universal caching heuristics fail in opposite directions.** On spaced agent traffic (`0, 1, 10, 11, 20, 21m`), a mixed `block[0]=1h, block[1]=5m` policy cuts cost by **17.51%** below the best uniform-TTL policy (`58,400` vs `70,800` base-token equivalents) and **42.75%** below uncached (`102,000`). On the **exact same prompts** sent every `30s`, that identical mixed policy causes a **+11.45% cost regression** (`58,400` vs `52,400` for uniform `5m`).
- **One volatile expression busts your entire KV prefix.** Injecting `datetime.now()`, `uuid.uuid4()`, an unsorted `set`, or `json.dumps(tools)` without `sort_keys=True` into a system prompt or tool block forces full cache rewrites on every turn.
- **Provider cache rules are full of sharp cliffs.** Opus 4.5 and Haiku 4.5 enforce a **4,096-token** cache minimum (not 1,024 like Sonnet); lookback checks **20 inclusive positions** (distance 19 hits, distance 20 misses); TTL expires from **request arrival** (not response completion); concurrent in-flight writes aren't visible until ready; and mixed-TTL rules exclude a `5m` hit before a missed `1h` breakpoint.

CacheToll compiles your recorded traffic traces into the **exact minimum-cost legal breakpoint placement**, calibrates against provider-reported `usage` tokens (withholding savings certificates whenever simulated usage diverges or lacks evidence), gates CI PRs against cost regressions, and statically lints Python prompt builders without executing a single line of target code.

---

## 1-Second Zero-Config Demo

```bash
uv pip install -e .
cachetoll demo
```

Real measured output on `claude-sonnet-4-5` (`anthropic-prompt-caching-2026-01` rule pack):

| Workload | Strategy | Policy | Base-Tok Equiv | Total Cost (USD) | vs Optimal |
|---|---|---|---:|---:|---:|
| Spaced (`0,1,10,11,20,21m`) | `no_cache` | `disabled` | `102,000.0` | `$0.306000` | `+74.66%` |
| Spaced (`0,1,10,11,20,21m`) | `auto_last_block_5m` | `block[last]=5m` | `127,500.0` | `$0.382500` | `+118.32%` |
| Spaced (`0,1,10,11,20,21m`) | `best_uniform_5m` | `block[1]=5m` | `70,800.0` | `$0.212400` | `+21.23%` |
| Spaced (`0,1,10,11,20,21m`) | `best_uniform_1h` | `block[0]=1h` | `74,000.0` | `$0.222000` | `+26.71%` |
| **Spaced (`0,1,10,11,20,21m`)** | **`optimal_mixed_ttl`** | **`block[0]=1h, block[1]=5m`** | **`58,400.0`** | **`$0.175200`** | **`OPTIMAL`** |
| Bursty (`30s` intervals) | `optimal_mixed_ttl` | `block[0]=5m, block[1]=5m` | `52,400.0` | `$0.157200` | `OPTIMAL` |
| Bursty (`30s` intervals) | mixed `1h+5m` candidate | `block[0]=1h, block[1]=5m` | `58,400.0` | `$0.175200` | **`+11.45%` regression** |

---

## Core Capabilities

### 1. Faithful Offline Cache Replay Engine (`cachetoll replay`)
- **Versioned, SHA-256-identified provider rule packs** (`src/cachetoll/rules/anthropic_2026_01.json`) with exact official rates (`claude-sonnet-4-5` `$3/MTok` / `1024 min`, `claude-opus-4-5` `$5/MTok` / `4096 min`, `claude-haiku-4-5` `$1/MTok` / `4096 min`, `claude-3-7-sonnet` `$3/MTok` / `1024 min`). Unknown models fail loudly with `UnsupportedModelError`.
- **Exact Anthropic cache physics:**
  - Monotonic mixed-TTL ordering (`1h` breakpoints strictly before `5m` breakpoints, `<= 4` breakpoints).
  - Exact 20-position inclusive backward lookback window (distance `0..19` hits; distance `>= 20` misses).
  - Arrival-anchored TTL expiry & refresh-on-hit in exact integer microseconds (zero IEEE-754 boundary drift).
  - Independent concurrent in-flight write visibility (`response_ready_s`) with full and partial in-flight miss diagnostics.
  - Anthropic mixed-TTL hit qualification (a `5m` entry cannot satisfy or precede a missed `1h` breakpoint).
  - Request-specific sliding last-block (`-1`) collision legality (rejects conflicting TTL collisions, walks back over trailing empty blocks).
  - Per-workspace (`workspace_id`) and invalidation-dimension (`cache_key_salt`) isolation + `tools -> system -> message` hierarchy validation.
- **Ground-truth calibration gate:** Replays per-request recorded `explicit_ttl` markers against provider-reported `observed_usage` (including optional `ephemeral_5m_input_tokens` / `ephemeral_1h_input_tokens`). Savings certificates are strictly withheld unless `EXACT_OPTIMAL`, `CALIBRATED`, and `>= 50%` positive observation coverage.

### 2. Semantics-Preserving Exact Mixed-TTL Optimizer (`cachetoll optimize`)
- Modifies **only** `cache_control` breakpoint positions and TTLs (`none` / `5m` / `1h`) — never reorders tools/messages or compacts content.
- Single-pass exact enumeration over all $\sum_{k=0}^{\min(K, n)} \binom{n}{k}(k+1)$ request-legal monotonic policies, cross-checked against full replay (`assert` kernel parity) and independently verified via Hypothesis Cartesian-product property tests over all 1–4 breakpoint policies.
- Compares against 6 named baselines (`no_cache`, `auto_last_block_5m`, `longest_stable_prefix_5m`, `longest_stable_prefix_1h`, `best_uniform_5m`, `best_uniform_1h`), guarantees incumbent dominance even in `BOUNDED_BEST` mode, and explicitly warns when caching increases cost.
- Exports machine-readable `OptimizationReport` JSON, portable `CachePolicy` JSON, and zero-CDN HTML comparison reports.

### 3. Exact Rational CI Cost-Regression Gate (`cachetoll check`)
```bash
cachetoll check traffic.jsonl \
  --baseline policies/prod.json \
  --candidate policies/pr.json \
  --model claude-sonnet-4-5 \
  --max-regression-pct 2.0
```
Evaluates thresholds using exact unrounded `Decimal` ratios (preventing sub-0.01% regressions from slipping past `0.0%` gates).

### 4. Non-Executing Tiered Python AST Linter (`cachetoll lint`)
```bash
cachetoll lint src/ --sarif cachetoll.sarif
```
- **Zero code execution:** Parses raw bytes via `ast.parse` only (BOM and PEP 263 safe; never imports or runs target code).
- **Recursive, scope- and import-aware taint analysis:** Handles `if`/`for`/`while`/`with`/`try`/`match`, import aliases (`import time as t`, `from datetime import datetime as dt`), closures, clean reassignment taint clearing, comprehension shadowing, `AugAssign`, attribute/subscript targets, API call sinks (`messages.create`/`stream`/`count_tokens`, `await`, `return`, `**{...}`), cached-prefix position awareness (never flags the final uncached user message!), and determinism wrappers (`sorted(set(...))`, `len(set(...))`, `x in {...}`).
- **One-sided confidence tiers:**
  - `BUSTS`: High-precision volatile source flowing into a cached prefix (`datetime.now`, `uuid4`, `time.time`, `random.*`, unsorted `set`).
  - `MAYBE`: Probable instability (`json.dumps` without `sort_keys=True`, `os.getenv`, `os.environ[...]`).
  - `UNKNOWN`: External/dynamic sources (`Path.read_text`, `open().read`, `yaml.safe_load`, `eval`, syntax/read errors) that static AST analysis cannot prove cache-stable.
- Exports **SARIF 2.1.0** with exact 1-based Unicode character columns and percent-encoded URIs.

---

## Verified Benchmark (`CacheTollBench`)

Run the bundled 25-case calibration & physics suite:

```bash
cachetoll bench
```

Measured result (Python 3.13.12, macOS arm64):
- **CacheTollBench:** `25 / 25` passed (**100.0% accuracy**) in **5.1 ms**
- **Test suite:** `41 / 41` passed in **0.58 s** (including independent 4-breakpoint Hypothesis Cartesian-product optimality proofs & 22 adversarial review regressions)
- **Static checks:** `mypy --strict` (0 issues across 18 source files), `ruff check` (0 issues), zero `pytest` imports in runtime core

---

## CLI Reference

| Command | Purpose |
|---|---|
| `cachetoll demo` | 1-second showcase of mixed-TTL savings, burst regressions, and AST taint findings |
| `cachetoll replay TRACE.jsonl [--policy P.json]` | Replay trace under a static policy or per-request recorded markers + calibration |
| `cachetoll optimize TRACE.jsonl [--html R.html --policy-out P.json]` | Compile optimal legal mixed-TTL policy + baseline comparison |
| `cachetoll check TRACE.jsonl --baseline B.json --candidate C.json` | Exact CI cost-regression gate |
| `cachetoll lint PATH [--sarif OUT.sarif --fail-on-maybe]` | Non-executing Python AST prompt-cache linter |
| `cachetoll bench [--json-out B.json]` | Run the 25-case `CacheTollBench` suite |
| `cachetoll list-models` | List versioned models and pricing in the active rule pack |

*(Alias `ct` is also installed.)*

---

## Architecture

See [docs/DESIGN.md](docs/DESIGN.md) for the formal specification of the replay physics, mixed-TTL optimization problem, calibration certificate criteria, and AST taint rules.

## License

Apache-2.0 — see [LICENSE](LICENSE).
