"""Adapter promotion decisions require a matched benchmark and a strict gain."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from sonec.training.promotion import decide_promotion, write_promotion_report


def _payload(lora: float, base: float = 0.5) -> dict:
    return {
        "protocol": {
            "harness_version": "test-v1",
            "suite_sha256": "abc123",
            "task_count": 10,
            "repetitions": 3,
            "tool_names": ["fs_read", "fs_patch"],
        },
        "summary": {
            "arms": [
                {"kind": "lora", "pass_rate": lora},
                {"kind": "base", "pass_rate": base},
            ]
        },
    }


def _write(path: Path, payload: dict) -> Path:
    path.write_text(json.dumps(payload), encoding="utf-8")
    return path


def test_first_adapter_must_beat_same_run_base(tmp_path: Path) -> None:
    report = _write(tmp_path / "candidate.json", _payload(0.6))
    assert decide_promotion(report)["promote"] is True
    assert decide_promotion(_write(tmp_path / "tie.json", _payload(0.5)))["promote"] is False


def test_retrain_must_strictly_beat_existing_adapter(tmp_path: Path) -> None:
    baseline = _write(tmp_path / "baseline.json", _payload(0.7))
    candidate = _write(tmp_path / "candidate.json", _payload(0.8))
    assert decide_promotion(candidate, baseline)["promote"] is True
    assert decide_promotion(_write(tmp_path / "regression.json", _payload(0.6)), baseline)["promote"] is False


def test_rejects_protocol_mismatch_and_writes_audit_report(tmp_path: Path) -> None:
    baseline = _write(tmp_path / "baseline.json", _payload(0.5))
    changed = _payload(0.8)
    changed["protocol"]["repetitions"] = 1
    with pytest.raises(ValueError, match="protocol mismatch"):
        decide_promotion(_write(tmp_path / "candidate.json", changed), baseline)

    output = tmp_path / "nested" / "PROMOTION_REPORT.json"
    write_promotion_report({"promote": True}, output)
    assert json.loads(output.read_text(encoding="utf-8")) == {"promote": True}
