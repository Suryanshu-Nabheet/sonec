"""WorldBench, corpora, train export, local provider tests."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

from sonec.core.config import load_settings
from sonec.eval.corpora import DEFAULT_CORPORA, CorpusRepo, sync_repo, write_default_yaml
from sonec.eval.harness import EvalHarness
from sonec.eval.worldbench import build_worldbench_tasks, write_worldbench
from sonec.ide.mcp_server import TOOLS
from sonec.training.export import export_from_rollouts
from sonec.training.rollouts import run_rollouts_sync


def test_worldbench_size_and_tags() -> None:
    tasks = build_worldbench_tasks()
    assert len(tasks) >= 30
    tags = {t for task in tasks for t in task.tags}
    assert "vscode" in tags
    assert "bun" in tags
    assert "codex" in tags or "agent" in tags


def test_write_worldbench(tmp_path: Path) -> None:
    path = write_worldbench(tmp_path / "worldbench_v1.json")
    assert path.exists()
    assert "sealed" in path.read_text(encoding="utf-8")


def test_corpora_yaml(tmp_path: Path) -> None:
    path = write_default_yaml(tmp_path / "corpora.yaml")
    assert path.exists()
    assert any(r["id"] == "vscode-extension-samples" for r in DEFAULT_CORPORA)
    expanded = {repo["id"]: repo for repo in DEFAULT_CORPORA}
    for repo_id in ("fastapi", "pydantic", "ruff"):
        assert len(expanded[repo_id]["ref"]) == 40
        assert expanded[repo_id]["license_spdx"] == "MIT"


def test_real_repository_training_task_has_working_deterministic_grader(
    tmp_path: Path,
) -> None:
    suite_path = Path("examples/training/repository_tasks_v1.json")
    task = EvalHarness.load_tasks(suite_path)[0]
    assert task.seed_snapshot == "fastapi"
    assert task.checks[0].kind == "command"
    test_path = tmp_path / "sonec_task_test.py"
    test_path.write_text(task.seed_files[test_path.name], encoding="utf-8")
    package = tmp_path / "fastapi"
    package.mkdir()
    source_path = package / "utils.py"
    source_path.write_text(
        "from typing import Any\n"
        "def deep_dict_update(main_dict: dict[Any, Any], update_dict: dict[Any, Any]) -> None:\n"
        "    for key, value in update_dict.items():\n"
        "        if key in main_dict and isinstance(main_dict[key], dict) and isinstance(value, dict):\n"
        "            deep_dict_update(main_dict[key], value)\n"
        "        elif key in main_dict and isinstance(main_dict[key], list) and isinstance(value, list):\n"
        "            main_dict[key] = main_dict[key] + value\n"
        "        else:\n"
        "            main_dict[key] = value\n",
        encoding="utf-8",
    )

    before = subprocess.run(
        [sys.executable, test_path.name], cwd=tmp_path, capture_output=True, check=False
    )
    assert before.returncode != 0
    source_path.write_text(
        source_path.read_text(encoding="utf-8").replace(
            "        else:\n",
            "        elif key in main_dict and isinstance(main_dict[key], tuple) and isinstance(value, tuple):\n"
            "            main_dict[key] = main_dict[key] + value\n"
            "        else:\n",
            1,
        ),
        encoding="utf-8",
    )
    after = subprocess.run(
        [sys.executable, test_path.name], cwd=tmp_path, capture_output=True, check=False
    )
    assert after.returncode == 0, after.stdout.decode() + after.stderr.decode()


def test_operation_id_training_task_grader_detects_nondeterminism(tmp_path: Path) -> None:
    task = EvalHarness.load_tasks(Path("examples/training/repository_tasks_v1.json"))[1]
    assert task.seed_snapshot == "fastapi"
    test_path = tmp_path / "sonec_task_test_operation_id.py"
    test_path.write_text(task.seed_files[test_path.name], encoding="utf-8")
    package = tmp_path / "fastapi"
    package.mkdir()
    source_path = package / "utils.py"
    source_path.write_text(
        "import re\n"
        "def generate_unique_id(route: 'APIRoute') -> str:\n"
        "    operation_id = f'{route.name}{route.path_format}'\n"
        "    operation_id = re.sub(r'\\W', '_', operation_id)\n"
        "    assert route.methods\n"
        "    operation_id = f'{operation_id}_{list(route.methods)[0].lower()}'\n"
        "    return operation_id\n",
        encoding="utf-8",
    )
    before = subprocess.run(
        [sys.executable, test_path.name], cwd=tmp_path, capture_output=True, check=False
    )
    assert before.returncode != 0
    source_path.write_text(
        source_path.read_text(encoding="utf-8").replace(
            "list(route.methods)[0]", "sorted(route.methods)[0]", 1
        ),
        encoding="utf-8",
    )
    after = subprocess.run(
        [sys.executable, test_path.name], cwd=tmp_path, capture_output=True, check=False
    )
    assert after.returncode == 0, after.stdout.decode() + after.stderr.decode()


def test_corpora_sync_pins_commit_and_checks_license(tmp_path: Path) -> None:
    source = tmp_path / "source"
    source.mkdir()
    subprocess.run(["git", "init", "-q", str(source)], check=True)
    subprocess.run(["git", "-C", str(source), "config", "user.name", "Test"], check=True)
    subprocess.run(
        ["git", "-C", str(source), "config", "user.email", "test@example.com"], check=True
    )
    (source / "LICENSE").write_text("MIT License\nPermission granted.\n")
    subprocess.run(["git", "-C", str(source), "add", "LICENSE"], check=True)
    subprocess.run(["git", "-C", str(source), "commit", "-qm", "initial"], check=True)
    commit = subprocess.run(
        ["git", "-C", str(source), "rev-parse", "HEAD"],
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()

    result = sync_repo(
        CorpusRepo(
            id="sample",
            url=str(source),
            ref=commit,
            license_spdx="MIT",
        ),
        tmp_path / "dest",
    )
    assert result["status"] == "cloned"
    assert result["git_commit"] == commit
    assert result["license_verified"] is True
    assert result["origin"] == str(source)
    assert result["working_tree_clean"] is True


def test_local_settings_defaults() -> None:
    settings = load_settings()
    assert settings.provider == "local"
    assert settings.model == "mlx-community/Qwen3.5-2B-4bit"
    assert settings.resolved_base_url().endswith("/v1")
    assert settings.require_api_key() == "local"


def test_train_export_from_rollouts(tmp_path: Path) -> None:
    from sonec.eval.sonecbench import build_sonecbench_tasks

    tasks = build_sonecbench_tasks()[:1]
    run_rollouts_sync(tasks, tmp_path / "rollouts", group_size=1)
    written = export_from_rollouts(
        tmp_path / "rollouts" / "rollouts.jsonl",
        tmp_path / "train",
        sealed_ids=set(),
    )
    assert "chat" in written
    assert written["chat"].exists()
    assert (tmp_path / "train" / "manifest.json").exists()


def test_mcp_tools_registered() -> None:
    names = {t["name"] for t in TOOLS}
    assert "sonec_run" in names
    assert "sonec_version" in names
