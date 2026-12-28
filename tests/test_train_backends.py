"""CUDA / Unsloth / Axolotl / CPU backend selection tests."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

from sonec.training.backends import (
    ADAPTER_DIRS,
    CPU_BASE_HF,
    detect_backend,
    run_cpu_sft,
    write_axolotl_config,
    write_unsloth_dataset,
)
from sonec.training.lora import select_lora_target_modules


def test_detect_backend_explicit_mlx() -> None:
    info = detect_backend("mlx")
    assert info.name == "mlx"
    assert info.adapter_dir == ADAPTER_DIRS["mlx"]


def test_lora_targets_include_available_gated_deltanet_projections() -> None:
    targets = select_lora_target_modules(
        [
            "model.layers.0.self_attn.q_proj",
            "model.layers.0.linear_attn.in_proj_qkv",
            "model.layers.0.linear_attn.in_proj_z",
            "model.layers.0.linear_attn.out_proj",
        ]
    )
    assert targets == ["q_proj", "in_proj_qkv", "in_proj_z", "out_proj"]


def test_detect_backend_explicit_unsloth() -> None:
    info = detect_backend("unsloth")
    assert info.name == "unsloth"
    assert info.adapter_dir == ADAPTER_DIRS["unsloth"]
    # This CI host has no CUDA — must report unavailable, not fake-ready.
    assert info.available is False
    assert "CUDA" in info.detail or "unsloth" in info.detail.lower()


def test_detect_backend_explicit_cpu() -> None:
    info = detect_backend("cpu")
    assert info.name == "cpu"
    assert info.adapter_dir == ADAPTER_DIRS["cpu"]
    assert info.base_model == CPU_BASE_HF
    # Availability depends on whether torch/peft are installed in this env.
    assert isinstance(info.available, bool)
    assert info.detail


def test_detect_backend_auto_never_crashes() -> None:
    info = detect_backend("auto")
    assert info.name in {"mlx", "unsloth", "axolotl", "cpu"}
    assert info.adapter_dir.name.startswith("sonec-sft-")


def test_adapter_dirs_include_cpu() -> None:
    assert "cpu" in ADAPTER_DIRS
    assert ADAPTER_DIRS["cpu"].name == "sonec-sft-cpu"


def test_write_unsloth_dataset(tmp_path: Path) -> None:
    mlx = tmp_path / "mlx_data"
    mlx.mkdir()
    (mlx / "train.jsonl").write_text(
        json.dumps(
            {
                "messages": [
                    {"role": "user", "content": "hi"},
                    {"role": "assistant", "content": "yo"},
                ]
            }
        )
        + "\n",
        encoding="utf-8",
    )
    out = write_unsloth_dataset(mlx, tmp_path / "messages.jsonl")
    rows = [
        json.loads(line)
        for line in out.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert len(rows) == 1
    assert rows[0]["messages"][0]["role"] == "user"


def test_write_unsloth_validation_dataset(tmp_path: Path) -> None:
    mlx = tmp_path / "mlx_data"
    mlx.mkdir()
    valid_row = {"messages": [{"role": "user", "content": "validation"}]}
    (mlx / "valid.jsonl").write_text(json.dumps(valid_row) + "\n", encoding="utf-8")
    out = write_unsloth_dataset(mlx, tmp_path / "valid_messages.jsonl", split="valid")
    assert json.loads(out.read_text(encoding="utf-8"))["messages"][0]["content"] == "validation"


def test_cpu_sft_passes_validation_split_to_trainer(tmp_path: Path, monkeypatch) -> None:
    import sonec.training.backends as backends

    data = tmp_path / "mlx_data"
    data.mkdir()
    row = {"messages": [{"role": "user", "content": "task"}]}
    for split in ("train", "valid"):
        (data / f"{split}.jsonl").write_text(json.dumps(row) + "\n", encoding="utf-8")
    seen: dict[str, object] = {}

    def fake_run(command, **kwargs):
        seen["command"] = command
        return SimpleNamespace(returncode=0, stdout="", stderr="")

    monkeypatch.setattr(backends.subprocess, "run", fake_run)
    monkeypatch.setattr(backends, "_adapter_ready", lambda _: True)
    report = run_cpu_sft(
        data_dir=data,
        adapter_path=tmp_path / "adapter",
        model="small-test-model",
    )
    command = seen["command"]
    assert isinstance(command, list)
    assert "--valid-data" in command
    assert str(tmp_path / "adapter" / "valid_messages.jsonl") in command
    assert report.ok
    assert report.paths["valid_data"]


def test_write_axolotl_config(tmp_path: Path) -> None:
    valid = tmp_path / "valid.jsonl"
    valid.write_text('{"messages": []}\n', encoding="utf-8")
    template = Path("configs/sft/axolotl_qlora.yml")
    assert template.exists()
    out = write_axolotl_config(
        template=template,
        out_path=tmp_path / "run.yml",
        dataset_path=tmp_path / "train.jsonl",
        valid_dataset_path=valid,
        output_dir=tmp_path / "ckpt",
        max_steps=120,
    )
    text = out.read_text(encoding="utf-8")
    assert "max_steps: 120" in text
    assert "Qwen/Qwen3.5-2B" in text
    assert "chat_template" in text
    assert "test_datasets:" in text
    assert str(valid) in text
