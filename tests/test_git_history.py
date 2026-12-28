"""Tests for license-aware real Git patch SFT mining."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

import pytest
from sonec.training.git_history import combine_patch_corpora, mine_git_history
from sonec.training.pipeline import DatasetManifest, TrainingExample, TrajectoryStep


def _git(repo: Path, *args: str) -> str:
    result = subprocess.run(
        ["git", "-C", str(repo), *args],
        check=True,
        capture_output=True,
        text=True,
    )
    return result.stdout.strip()


def _commit(repo: Path, message: str, body: str | None = None) -> None:
    subprocess.run(["git", "-C", str(repo), "add", "."], check=True)
    command = ["git", "-C", str(repo), "commit", "-qm", message]
    if body:
        command.extend(["-m", body])
    subprocess.run(command, check=True)


def test_mine_git_history_exports_license_verified_patch_sft(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    repo.mkdir()
    _git(repo, "init", "-q")
    _git(repo, "config", "user.name", "Test")
    _git(repo, "config", "user.email", "test@example.com")
    (repo / "LICENSE").write_text("MIT License\nPermission granted.\n")
    (repo / "module.py").write_text("def total(values):\n    return sum(values)\n")
    _commit(repo, "Initial implementation")
    (repo / "module.py").write_text(
        "def total(values):\n    return sum(value or 0 for value in values)\n"
    )
    _commit(
        repo,
        "Handle empty values in total calculation",
        "Treat missing entries as zero to avoid raising during aggregation.",
    )
    (repo / "module.py").write_text(
        'def total(values):\n    """Sum values, treating missing entries as zero."""\n'
        "    return sum(value or 0 for value in values)\n"
    )
    _commit(repo, "Document handling of empty values")

    out = tmp_path / "dataset"
    summary = mine_git_history(repo, out, license_spdx="MIT")
    rows = [json.loads(line) for line in (out / "train.jsonl").read_text().splitlines()]
    assert summary["examples"] == 3
    assert summary["train_examples"] + summary["valid_examples"] == 3
    assert (out / "valid.jsonl").exists()
    assert "MIT License" in (out / "SOURCE_LICENSE.txt").read_text()
    assert summary["graded_agent_trajectories"] == 0
    assert rows[0]["metadata"]["data_kind"] == "git_commit_patch_sft"
    assert rows[0]["metadata"]["graded"] is False
    task_text = "\n".join(row["messages"][0]["content"] for row in rows)
    patch_text = "\n".join(row["messages"][1]["content"] for row in rows)
    assert "Handle empty values" in task_text
    assert "Treat missing entries as zero" in task_text
    assert "return sum(value or 0" in patch_text


def test_mine_git_history_rejects_unverified_license_and_dirty_repo(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    repo.mkdir()
    _git(repo, "init", "-q")
    _git(repo, "config", "user.name", "Test")
    _git(repo, "config", "user.email", "test@example.com")
    (repo / "LICENSE").write_text("MIT License\n")
    (repo / "code.py").write_text("VALUE = 1\n")
    _commit(repo, "Initial implementation")

    with pytest.raises(ValueError, match="did not verify"):
        mine_git_history(repo, tmp_path / "out", license_spdx="Apache-2.0")

    (repo / "code.py").write_text("VALUE = 2\n")
    with pytest.raises(ValueError, match="clean worktree"):
        mine_git_history(repo, tmp_path / "out", license_spdx="MIT")


def test_combine_patch_corpora_preserves_splits_and_licenses(tmp_path: Path) -> None:
    inputs = []
    for name, license_name, license_text in (
        ("mit-repo", "MIT", "MIT License\nTerms"),
        ("apache-repo", "Apache-2.0", "Apache License\nTerms"),
    ):
        source = tmp_path / name
        source.mkdir()
        example = TrainingExample(
            id=f"{name}-commit",
            task="Add a behavior",
            trajectory=[
                TrajectoryStep(role="user", content="Add a behavior"),
                TrajectoryStep(role="assistant", content="```diff\n+pass\n```"),
            ],
            outcome="success",
            metadata={"data_kind": "git_commit_patch_sft", "graded": False},
        )
        DatasetManifest(name=name, examples=[example]).save(source / "manifest.json")
        (source / "train.jsonl").write_text(
            json.dumps({"id": example.id, "task": example.task, "messages": []}) + "\n"
        )
        (source / "valid.jsonl").write_text(
            json.dumps({"id": f"{name}-valid", "task": "Check behavior", "messages": []})
            + "\n"
        )
        (source / "SOURCE_LICENSE.txt").write_text(license_text)
        (source / "summary.json").write_text(
            json.dumps(
                {
                    "data_kind": "git_commit_patch_sft_only",
                    "license_verified": True,
                    "license_spdx": license_name,
                    "license_copy": "SOURCE_LICENSE.txt",
                    "source_repo": name,
                    "source_head": "abc123",
                    "examples": 2,
                }
            )
        )
        inputs.append(source)

    out = tmp_path / "combined"
    summary = combine_patch_corpora(inputs, out)
    assert summary["examples"] == 4
    assert summary["train_examples"] == 2
    assert summary["valid_examples"] == 2
    assert len(summary["license_copies"]) == 2
    assert len((out / "train.jsonl").read_text().splitlines()) == 2
    assert len((out / "valid.jsonl").read_text().splitlines()) == 2
