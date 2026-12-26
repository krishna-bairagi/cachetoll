"""One-sided tiered non-executing Python AST cache-buster taint linter."""

from cachetoll.lint.ast_linter import lint_path, lint_source

__all__ = ["lint_path", "lint_source"]
