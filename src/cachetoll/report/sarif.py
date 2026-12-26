"""SARIF 2.1.0 exporter for CacheToll AST linter findings."""

from __future__ import annotations

from typing import Any

from cachetoll.lint.ast_linter import format_sarif_uri
from cachetoll.models import LintReport, LintTier


def lint_report_to_sarif(report: LintReport) -> dict[str, Any]:
    """Convert a ``LintReport`` into a valid SARIF 2.1.0 dictionary with exact 1-based Unicode columns."""
    rules_map: dict[str, dict[str, Any]] = {}
    results: list[dict[str, Any]] = []

    for f in report.findings:
        rule_id = f"cachetoll/{f.rule_id}"
        level = (
            "error"
            if f.tier == LintTier.BUSTS
            else ("warning" if f.tier == LintTier.MAYBE else "note")
        )
        if rule_id not in rules_map:
            rules_map[rule_id] = {
                "id": rule_id,
                "name": f.rule_id,
                "shortDescription": {
                    "text": f"CacheToll prompt-cache lint ({f.tier.value}): {f.rule_id}"
                },
                "defaultConfiguration": {"level": level},
            }
        results.append(
            {
                "ruleId": rule_id,
                "level": level,
                "message": {"text": f"[{f.tier.value.upper()}] {f.summary}"},
                "locations": [
                    {
                        "physicalLocation": {
                            "artifactLocation": {"uri": format_sarif_uri(f.file_path)},
                            "region": {
                                "startLine": max(1, f.line),
                                "startColumn": max(1, f.col + 1),
                            },
                        }
                    }
                ],
                "properties": {"tier": f.tier.value, "recommendation": f.recommendation},
            }
        )

    return {
        "$schema": "https://json.schemastore.org/sarif-2.1.0.json",
        "version": "2.1.0",
        "runs": [
            {
                "tool": {
                    "driver": {
                        "name": "cachetoll",
                        "version": "0.1.0",
                        "informationUri": "https://github.com/krishna-bairagi/cachetoll",
                        "rules": list(rules_map.values()),
                    }
                },
                "results": results,
            }
        ],
    }
