"""CacheTollBench: 22-case calibrated benchmark suite across cache physics, mixed-TTL optimization, and AST linting."""

from cachetoll.bench.suite import build_mixed_ttl_workload, run_benchmark

__all__ = ["build_mixed_ttl_workload", "run_benchmark"]
