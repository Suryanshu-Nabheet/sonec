"""Quality gate for promoting a locally trained adapter."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

_MATCHED_FIELDS = ("harness_version", "suite_sha256", "task_count", "repetitions", "tool_names")


def _load(path: Path) -> dict[str, Any]:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"cannot read comparison report {path}: {exc}") from exc
    if not isinstance(payload, dict) or not isinstance(payload.get("protocol"), dict):
        raise ValueError(f"invalid comparison report: {path}")
    if not isinstance(payload.get("summary", {}).get("arms"), list):
        raise ValueError(f"comparison report has no arm summaries: {path}")
    return payload


def _arm(payload: dict[str, Any], kind: str) -> dict[str, Any]:
    rows = [row for row in payload["summary"]["arms"] if row.get("kind") == kind]
    if len(rows) != 1:
        raise ValueError(f"expected exactly one {kind!r} arm, found {len(rows)}")
    row = rows[0]
    rate = row.get("pass_rate")
    if not isinstance(rate, (int, float)) or not math.isfinite(rate) or not 0 <= rate <= 1:
        raise ValueError(f"invalid pass_rate on {kind!r} arm")
    return row


def decide_promotion(candidate_path: Path, baseline_path: Path | None = None) -> dict[str, Any]:
    """Accept only a strict pass-rate gain under an identical benchmark protocol."""
    candidate = _load(candidate_path)
    candidate_lora = _arm(candidate, "lora")
    if baseline_path is None:
        reference_report = candidate
        reference = _arm(candidate, "base")
        reference_name = "same-run base"
    else:
        reference_report = _load(baseline_path)
        reference = _arm(reference_report, "lora")
        reference_name = "previous adapter"
        for field in _MATCHED_FIELDS:
            if candidate["protocol"].get(field) != reference_report["protocol"].get(field):
                raise ValueError(f"benchmark protocol mismatch for {field}")

    old_rate = float(reference["pass_rate"])
    new_rate = float(candidate_lora["pass_rate"])
    return {
        "promote": new_rate > old_rate,
        "candidate_pass_rate": new_rate,
        "reference_pass_rate": old_rate,
        "reference": reference_name,
        "candidate_report": str(candidate_path),
        "baseline_report": str(baseline_path) if baseline_path else None,
        "reason": (
            "candidate has a strictly higher pass rate"
            if new_rate > old_rate
            else "candidate did not strictly improve pass rate"
        ),
    }


def write_promotion_report(result: dict[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
