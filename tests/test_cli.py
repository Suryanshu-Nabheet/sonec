"""CLI smoke tests."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

from sonec.cli.main import app
from sonec.training.backends import BackendInfo
from typer.testing import CliRunner

runner = CliRunner()


def test_version() -> None:
    result = runner.invoke(app, ["version"])
    assert result.exit_code == 0
    assert "1.5.0" in result.stdout


def test_train_prints_optional_extra_names(monkeypatch) -> None:
    import sonec.training.backends as backends
    import sonec.training.specialize as specialize
    import sonec.training.weights as weights

    monkeypatch.setattr(
        backends,
        "detect_backend",
        lambda _backend: BackendInfo(
            name="cpu",
            available=False,
            detail="Linux CUDA: pip install 'sonec[train-cuda]'",
            adapter_dir=Path("missing"),
            base_model="Qwen/Qwen2.5-0.5B-Instruct",
        ),
    )
    monkeypatch.setattr(specialize, "run_train_step", lambda **_kwargs: [])
    monkeypatch.setattr(
        weights,
        "weight_status",
        lambda: SimpleNamespace(ready=False, detail="no adapter"),
    )

    result = runner.invoke(app, ["train", "--step", "--backend", "auto"])
    assert result.exit_code == 1
    assert "sonec[train-cuda]" in result.stdout
