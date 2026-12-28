"""Specialize training + trainbench tests."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from sonec.eval.trainbench import build_trainbench_tasks
from sonec.training.pipeline import DatasetGenerator, split_task_ids
from sonec.training.specialize import (
    assemble_sft_corpus,
    generate_gold_agent_examples,
    prepare_rollout_fuel,
)


def test_trainbench_size() -> None:
    tasks = build_trainbench_tasks(n=60)
    assert len(tasks) == 60
    assert all(t.id.startswith("train-") for t in tasks)


def test_task_split_is_stable_and_disjoint() -> None:
    tasks = [f"task-{index}" for index in range(24)]
    train, valid = split_task_ids(tasks)
    train_again, valid_again = split_task_ids(list(reversed(tasks)))
    assert train and valid
    assert train.isdisjoint(valid)
    assert train | valid == set(tasks)
    assert (train, valid) == (train_again, valid_again)


def test_trainbench_pyutil_pkggreet_kinds() -> None:
    tasks = build_trainbench_tasks(n=100)
    pyutil = [t for t in tasks if t.id.startswith("train-pyutil-")]
    pkggreet = [t for t in tasks if t.id.startswith("train-pkggreet-")]
    cli = [t for t in tasks if t.id.startswith("train-cli-")]
    clamp = [t for t in tasks if t.id.startswith("train-clamp-")]
    assert pyutil, "expected train-pyutil-* curriculum"
    assert pkggreet, "expected train-pkggreet-* curriculum"
    assert cli, "expected train-cli-* curriculum"
    assert clamp, "expected train-clamp-* curriculum"
    assert all(any(c.path == "src/util.py" for c in t.checks) for t in pyutil)
    assert all(any(c.path == "pkg/core.py" for c in t.checks) for t in pkggreet)
    # Must never collide with sealed A/B ids.
    sealed = {"py-util-main", "pkg-greet", "hard-fix-clamp", "hard-py-cli"}
    assert all(t.id not in sealed for t in tasks)


def test_gold_curriculum_openai_tool_calls() -> None:
    gen = DatasetGenerator("t")
    n = generate_gold_agent_examples(gen, n=24)
    assert n == 24
    examples = gen.manifest().examples
    assert len(examples) == 24
    toolish = [e for e in examples if any(s.tool_calls for s in e.trajectory)]
    assert toolish, "gold must include structured tool_calls"
    for e in toolish:
        for step in e.trajectory:
            assert not step.content.startswith("Calling tool")
            assert "<tool_call>" not in step.content
    tool_names = {
        call.get("name") or call.get("function", {}).get("name")
        for e in examples
        for step in e.trajectory
        for call in (step.tool_calls or [])
    }
    assert {"fs_patch", "memory_note", "memory_search"} <= tool_names


def test_identity_examples() -> None:
    from sonec.training.specialize import generate_identity_examples

    gen = DatasetGenerator("id")
    assert generate_identity_examples(gen, n=4) == 4
    for e in gen.manifest().examples:
        text = " ".join(s.content for s in e.trajectory)
        assert "Suryanshu Nabheet" in text
        assert "sonec" in text.lower()
        assert "Cursor" not in text
        assert "Copilot" not in text
        assert "Qwen" not in text


def test_gold_zero_skips() -> None:
    gen = DatasetGenerator("t")
    assert generate_gold_agent_examples(gen, n=0) == 0
    assert gen.manifest().examples == []


def test_prepare_fuel_and_corpus_mock(tmp_path: Path, monkeypatch) -> None:
    """Unit test uses mock fuel; production defaults to live."""
    monkeypatch.chdir(tmp_path)
    (tmp_path / "examples" / "benchmarks").mkdir(parents=True)
    fuel = prepare_rollout_fuel(
        tmp_path / "fuel", group_size=1, train_n=6, live=False
    )
    assert fuel.exists()
    # Mock fuel may yield few/no tool_calls — seed with gold for assemble
    paths = assemble_sft_corpus(rollouts_jsonl=fuel, out_dir=tmp_path / "corpus", gold_n=12)
    assert paths["mlx_train"].exists()
    text = paths["mlx_train"].read_text(encoding="utf-8")
    assert "tool_calls" in text
    assert "Calling tool" not in text
    source_manifest = json.loads(
        (tmp_path / "corpus" / "from_rollouts" / "manifest.json").read_text(encoding="utf-8")
    )
    assert len(source_manifest["source_sha256"]) == 64
    assert source_manifest["task_ids"]
    assert source_manifest["tool_schema_hashes"]
    train_tasks = {
        json.loads(line)["task"]
        for line in (tmp_path / "corpus" / "train_chat.jsonl").read_text().splitlines()
    }
    valid_tasks = {
        json.loads(line)["task"]
        for line in (tmp_path / "corpus" / "valid_chat.jsonl").read_text().splitlines()
    }
    assert train_tasks
    assert valid_tasks
    assert train_tasks.isdisjoint(valid_tasks)


def test_prepare_fuel_accepts_repository_task_suite(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.chdir(tmp_path)
    snapshot_root = tmp_path / "corpora"
    (snapshot_root / "repo" / "src").mkdir(parents=True)
    (snapshot_root / "repo" / "src" / "module.py").write_text("VALUE = 1\n")
    suite = tmp_path / "repo_tasks.json"
    suite.write_text(
        json.dumps(
            {
                "tasks": [
                    {
                        "id": "repo-task-1",
                        "name": "Inspect repo",
                        "prompt": "Inspect this repository and say hello.",
                        "seed_snapshot": "repo",
                        "checks": [],
                    }
                ]
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="snapshot_root"):
        prepare_rollout_fuel(
            tmp_path / "without_root",
            train_n=1,
            live=False,
            task_suite=suite,
        )

    fuel = prepare_rollout_fuel(
        tmp_path / "fuel",
        group_size=1,
        train_n=1,
        live=False,
        task_suite=suite,
        snapshot_root=snapshot_root,
    )
    metadata = json.loads((fuel.parent / "fuel_meta.json").read_text(encoding="utf-8"))
    assert metadata["suite"] == str(suite)
    assert len(metadata["suite_sha256"]) == 64
    assert metadata["tasks"] == 1


def test_run_train_step_can_skip_rl_for_corpus_sft(tmp_path: Path) -> None:
    from sonec.training.specialize import run_train_step

    corpus = tmp_path / "patch-corpus"
    corpus.mkdir()
    (corpus / "train.jsonl").write_text('{"messages": []}\n')
    reports = run_train_step(
        root=tmp_path,
        corpus_dir=corpus,
        backend="cpu",
        skip_sft=True,
        skip_rl=True,
    )
    rl = next(report for report in reports if report.phase == "rl_rejection")
    assert rl.ok
    assert rl.detail == "skipped by request"


def test_external_corpus_provenance_records_hashes_and_license(tmp_path: Path) -> None:
    from sonec.training.specialize import _external_corpus_provenance

    corpus = tmp_path / "corpus"
    corpus.mkdir()
    row = {
        "id": "source-abc123",
        "messages": [
            {"role": "user", "content": "Make a source change"},
            {"role": "assistant", "content": "```diff\\n+change\\n```"},
        ],
        "metadata": {
            "data_kind": "git_commit_patch_sft",
            "graded": False,
            "tool_trajectory": False,
            "commit": "abc123",
            "patch_sha256": "a" * 64,
            "license_spdx": "MIT",
        },
    }
    serialized = json.dumps(row) + "\n"
    (corpus / "train.jsonl").write_text(serialized)
    (corpus / "valid.jsonl").write_text(
        serialized.replace("source-abc123", "source-def456").replace("abc123", "def456")
    )
    (corpus / "SOURCE_LICENSE_MIT.txt").write_text("MIT License\n")
    (corpus / "summary.json").write_text(
        '{"data_kind":"combined_git_commit_patch_sft_only",'
        '"sources":[{"license_spdx":"MIT"}],'
        '"train_examples":1,"valid_examples":1,'
        '"license_copies":["SOURCE_LICENSE_MIT.txt"]}'
    )

    provenance = _external_corpus_provenance(corpus)
    assert len(provenance["train_sha256"]) == 64
    assert len(provenance["valid_sha256"]) == 64
    assert provenance["summary"]["data_kind"] == "combined_git_commit_patch_sft_only"


def test_external_corpus_provenance_rejects_malformed_rows(tmp_path: Path) -> None:
    from sonec.training.specialize import _external_corpus_provenance

    corpus = tmp_path / "corpus"
    corpus.mkdir()
    (corpus / "train.jsonl").write_text("{}\n")
    (corpus / "SOURCE_LICENSE_MIT.txt").write_text("MIT License\n")
    (corpus / "summary.json").write_text(
        '{"data_kind":"git_commit_patch_sft_only","license_spdx":"MIT",'
        '"license_copy":"SOURCE_LICENSE_MIT.txt","train_examples":1,"valid_examples":0}'
    )

    with pytest.raises(ValueError, match="missing or duplicate example id"):
        _external_corpus_provenance(corpus)


def test_mlx_sft_uses_active_python_interpreter(tmp_path: Path, monkeypatch) -> None:
    import sys
    from types import SimpleNamespace

    import sonec.training.specialize as specialize

    seen: dict[str, object] = {}

    def fake_run(command, **kwargs):
        seen["command"] = command
        adapter = Path(command[command.index("--adapter-path") + 1])
        (adapter / "adapters.safetensors").write_bytes(b"weights")
        return SimpleNamespace(returncode=0, stdout="", stderr="")

    monkeypatch.setattr(specialize.subprocess, "run", fake_run)
    report = specialize.run_mlx_sft(
        data_dir=tmp_path / "data",
        adapter_path=tmp_path / "adapter",
        model="test-model",
    )

    assert seen["command"][0] == sys.executable
    assert report.ok


def test_external_patch_corpus_is_combined_with_repository_rl_winners(
    tmp_path: Path, monkeypatch
) -> None:
    from types import SimpleNamespace

    import sonec.training.backends as backends
    import sonec.training.specialize as specialize
    import sonec.training.weights as weights

    corpus = tmp_path / "patch-corpus"
    corpus.mkdir()
    (corpus / "train.jsonl").write_text(
        '{"messages":[{"role":"assistant","content":"external patch"}]}\n'
    )
    suite = tmp_path / "repo_tasks.json"
    suite.write_text('{"tasks":[{"id":"repo-task","name":"repo","prompt":"fix it"}]}')
    adapter = tmp_path / "adapter"
    run_data_dirs: list[Path] = []

    monkeypatch.setattr(
        backends,
        "detect_backend",
        lambda _: SimpleNamespace(
            name="mlx", available=True, detail="ready", adapter_dir=adapter
        ),
    )

    def fake_sft(*, data_dir, **kwargs):
        run_data_dirs.append(data_dir)
        return SimpleNamespace(ok=True, detail="trained", paths={})

    monkeypatch.setattr(backends, "run_sft", fake_sft)

    def fake_rl(*, out_dir, **kwargs):
        (out_dir / "rollouts").mkdir(parents=True, exist_ok=True)
        (out_dir / "rollouts" / "rollouts.jsonl").write_text('{"id":"winner"}\n')
        (out_dir / "winners.jsonl").write_text('{"id":"winner"}\n')
        return specialize.TrainReport("rl_rejection", True, "winners=1/1 groups", {})

    monkeypatch.setattr(specialize, "run_rl_rejection_round", fake_rl)

    def fake_assemble(*, out_dir, **kwargs):
        mlx_dir = out_dir / "mlx_data"
        mlx_dir.mkdir(parents=True, exist_ok=True)
        train = mlx_dir / "train.jsonl"
        valid = mlx_dir / "valid.jsonl"
        train.write_text(
            '{"messages":[{"role":"assistant","content":"verified rollout"}]}\n'
        )
        valid.write_text('{"messages":[{"role":"assistant","content":"holdout"}]}\n')
        return {"mlx_dir": mlx_dir, "mlx_train": train}

    monkeypatch.setattr(specialize, "assemble_sft_corpus", fake_assemble)
    monkeypatch.setattr(
        weights,
        "weight_status",
        lambda _: SimpleNamespace(ready=True, detail="adapter ready"),
    )
    monkeypatch.setattr(weights, "write_product_manifest", lambda **_: tmp_path / "PRODUCT.json")
    monkeypatch.setattr(
        specialize, "write_product_modelfile", lambda **_: tmp_path / "Modelfile"
    )

    reports = specialize.run_train_step(
        root=tmp_path,
        corpus_dir=corpus,
        backend="mlx",
        sft_iters=30,
        gold_n=0,
        live_rl=True,
        task_suite=suite,
    )

    assert run_data_dirs[0] == corpus
    assert run_data_dirs[1].name == "combined_mlx_data"
    combined_train = (run_data_dirs[1] / "train.jsonl").read_text()
    assert "external patch" in combined_train
    assert "verified rollout" in combined_train
    report = json.loads((tmp_path / "artifacts" / "train" / "TRAIN_REPORT.json").read_text())
    assert report["training_data"]["rl"] == "live_model_rejection_rollouts_on_repository_task_suite"
    assert next(r for r in reports if r.phase == "rft_sft").ok

    run_data_dirs.clear()
    resumed = specialize.run_train_step(
        root=tmp_path,
        corpus_dir=corpus,
        backend="mlx",
        sft_iters=30,
        gold_n=0,
        skip_sft=True,
        rft_after_rl=True,
        live_rl=True,
        task_suite=suite,
    )
    assert len(run_data_dirs) == 1
    assert run_data_dirs[0].name == "combined_mlx_data"
    assert next(r for r in resumed if r.phase == "sft").detail == "skipped"
    assert next(r for r in resumed if r.phase == "rft_sft").ok
