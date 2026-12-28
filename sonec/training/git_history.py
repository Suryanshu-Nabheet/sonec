"""Mine license-verified source commits into patch-only SFT examples.

These examples teach code-edit patterns. They are not graded agent rollouts
and must never be counted as RL rewards or verified tool trajectories.
"""

from __future__ import annotations

import hashlib
import json
import subprocess
from pathlib import Path
from typing import Any

from sonec.training.pipeline import (
    DatasetGenerator,
    DatasetManifest,
    TrainingPipeline,
    split_examples_by_task,
)

SOURCE_SUFFIXES = {
    ".c",
    ".cc",
    ".cpp",
    ".cs",
    ".go",
    ".h",
    ".hpp",
    ".java",
    ".js",
    ".jsx",
    ".kt",
    ".php",
    ".py",
    ".rb",
    ".rs",
    ".scala",
    ".sh",
    ".sql",
    ".swift",
    ".ts",
    ".tsx",
}
EXCLUDED_PARTS = {
    "build",
    "dist",
    "node_modules",
    "target",
    "vendor",
}
EXCLUDED_NAMES = {
    "package-lock.json",
    "pnpm-lock.yaml",
    "yarn.lock",
}


def _git(repo: Path, *args: str) -> str:
    result = subprocess.run(
        ["git", "-C", str(repo), *args],
        capture_output=True,
        text=True,
        check=False,
    )
    if result.returncode:
        raise ValueError(result.stderr.strip() or f"git {' '.join(args)} failed")
    return result.stdout


def _license_matches(license_text: str, license_spdx: str) -> bool:
    markers = {"MIT": "MIT License", "Apache-2.0": "Apache License"}
    marker = markers.get(license_spdx)
    return bool(marker and marker in license_text[:512])


def _license_is_verified(repo: Path, license_spdx: str) -> bool:
    license_path = repo / "LICENSE"
    if not license_path.is_file():
        return False
    return _license_matches(
        license_path.read_text(encoding="utf-8", errors="replace"), license_spdx
    )


def _source_paths(names: list[str]) -> list[str]:
    return [
        name
        for name in names
        if Path(name).suffix.lower() in SOURCE_SUFFIXES
        and Path(name).name not in EXCLUDED_NAMES
        and not (set(Path(name).parts) & EXCLUDED_PARTS)
    ]


def mine_git_history(
    repo: Path,
    out_dir: Path,
    *,
    license_spdx: str,
    limit: int = 2000,
    max_patch_bytes: int = 40_000,
) -> dict[str, Any]:
    """Export recent, non-merge source commits as patch-only chat examples."""
    repo = repo.resolve()
    if limit < 1:
        raise ValueError("limit must be positive")
    if not (repo / ".git").exists():
        raise ValueError(f"not a Git repository: {repo}")
    if not _license_is_verified(repo, license_spdx):
        raise ValueError(f"LICENSE did not verify as {license_spdx}: {repo}")
    license_text = (repo / "LICENSE").read_text(encoding="utf-8", errors="replace")
    if _git(repo, "status", "--porcelain", "--untracked-files=all").strip():
        raise ValueError("source repository must have a clean worktree")

    origin_result = subprocess.run(
        ["git", "-C", str(repo), "remote", "get-url", "origin"],
        capture_output=True,
        text=True,
        check=False,
    )
    origin = origin_result.stdout.strip() if origin_result.returncode == 0 else None
    log = _git(
        repo,
        "log",
        "--no-merges",
        f"-n{limit}",
        "--name-only",
        "--format=@@@%H%x1f%s",
    )
    commits: list[tuple[str, str, list[str]]] = []
    for block in log.split("@@@")[1:]:
        lines = block.strip().splitlines()
        if not lines:
            continue
        fields = lines[0].split("\x1f", 1)
        if len(fields) == 2:
            commits.append((fields[0], fields[1], lines[1:]))
    generator = DatasetGenerator("git-history-patch-sft")
    skipped = {"no_source": 0, "large_patch": 0, "empty_patch": 0}
    commits_with_body = 0
    for commit, subject, changed_paths in commits:
        subject = subject.strip()
        if len(subject) < 12:
            continue
        paths = _source_paths(changed_paths)
        if not paths or len(paths) > 20:
            skipped["no_source"] += 1
            continue
        patch_text = _git(
            repo,
            "show",
            "--format=",
            "--no-ext-diff",
            "--no-renames",
            "--unified=3",
            commit,
            "--",
            *paths,
        )
        patch_bytes = patch_text.encode("utf-8")
        if not patch_text.strip() or "Binary files " in patch_text:
            skipped["empty_patch"] += 1
            continue
        if len(patch_bytes) > max_patch_bytes:
            skipped["large_patch"] += 1
            continue
        body = _git(repo, "show", "-s", "--format=%b", commit).strip()
        task = f"{subject}\n\n{body}" if body else subject
        commits_with_body += bool(body)
        generator.add_from_messages(
            example_id=f"{repo.name}-{commit[:12]}",
            task=task,
            messages=[
                {"role": "user", "content": f"Make this repository change:\n\n{task}"},
                {"role": "assistant", "content": f"```diff\n{patch_text.rstrip()}\n```"},
            ],
            outcome="success",
            metadata={
                "data_kind": "git_commit_patch_sft",
                "graded": False,
                "tool_trajectory": False,
                "source_repo": origin or str(repo),
                "license_spdx": license_spdx,
                "commit": commit,
                "patch_sha256": hashlib.sha256(patch_bytes).hexdigest(),
                "source_paths": paths,
            },
        )

    manifest = generator.manifest()
    if len(manifest.examples) < 2:
        raise ValueError(
            "fewer than two usable source commits; fetch more history or loosen filters"
        )
    train_examples, valid_examples = split_examples_by_task(manifest.examples)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "SOURCE_LICENSE.txt").write_text(license_text, encoding="utf-8")
    pipeline = TrainingPipeline(out_dir)
    pipeline.export_jsonl(manifest.model_copy(update={"examples": train_examples}), "train.jsonl")
    pipeline.export_jsonl(manifest.model_copy(update={"examples": valid_examples}), "valid.jsonl")
    manifest.save(out_dir / "manifest.json")
    summary = {
        "source_repo": origin or str(repo),
        "source_head": _git(repo, "rev-parse", "HEAD").strip(),
        "license_spdx": license_spdx,
        "license_verified": True,
        "license_copy": "SOURCE_LICENSE.txt",
        "source_commits_scanned": len(commits),
        "examples": len(manifest.examples),
        "examples_with_commit_body": commits_with_body,
        "train_examples": len(train_examples),
        "valid_examples": len(valid_examples),
        "skipped": skipped,
        "data_kind": "git_commit_patch_sft_only",
        "graded_agent_trajectories": 0,
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def combine_patch_corpora(inputs: list[Path], out_dir: Path) -> dict[str, Any]:
    """Merge verified patch-SFT outputs while retaining source license copies."""
    if len(inputs) < 2:
        raise ValueError("provide at least two patch-SFT corpus directories")
    train_rows: list[dict[str, Any]] = []
    valid_rows: list[dict[str, Any]] = []
    all_examples = []
    sources: list[dict[str, Any]] = []
    ids: set[str] = set()
    for source_dir in inputs:
        source_dir = source_dir.resolve()
        summary_path = source_dir / "summary.json"
        if not summary_path.is_file():
            raise ValueError(f"missing summary.json in {source_dir}")
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        if summary.get("data_kind") != "git_commit_patch_sft_only" or not summary.get(
            "license_verified"
        ):
            raise ValueError(f"refusing unverified or non-patch corpus: {source_dir}")
        source_manifest = DatasetManifest.load(source_dir / "manifest.json")
        all_examples.extend(source_manifest.examples)
        for split_name, target in (("train.jsonl", train_rows), ("valid.jsonl", valid_rows)):
            split_path = source_dir / split_name
            if not split_path.is_file():
                raise ValueError(f"missing {split_name} in {source_dir}")
            for line in split_path.read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                row = json.loads(line)
                example_id = str(row.get("id") or "")
                if not example_id or example_id in ids:
                    raise ValueError(f"missing or duplicate example id: {example_id!r}")
                ids.add(example_id)
                target.append(row)
        license_name = str(summary.get("license_copy") or "SOURCE_LICENSE.txt")
        source_license = source_dir / license_name
        if not source_license.is_file():
            raise ValueError(f"missing source license copy in {source_dir}")
        if not _license_matches(
            source_license.read_text(encoding="utf-8", errors="replace"),
            str(summary.get("license_spdx") or ""),
        ):
            raise ValueError(f"source license copy does not match summary: {source_dir}")
        sources.append(
            {
                "source_repo": summary.get("source_repo"),
                "source_head": summary.get("source_head"),
                "license_spdx": summary.get("license_spdx"),
                "examples": summary.get("examples", 0),
            }
        )

    out_dir.mkdir(parents=True, exist_ok=True)
    for filename, rows in (("train.jsonl", train_rows), ("valid.jsonl", valid_rows)):
        (out_dir / filename).write_text(
            "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows),
            encoding="utf-8",
        )
    DatasetManifest(name="combined-git-history-patch-sft", examples=all_examples).save(
        out_dir / "manifest.json"
    )
    license_copies: list[str] = []
    for source_dir in inputs:
        source_dir = source_dir.resolve()
        summary = json.loads((source_dir / "summary.json").read_text(encoding="utf-8"))
        source_license = source_dir / str(summary.get("license_copy") or "SOURCE_LICENSE.txt")
        repo_name = source_dir.name.replace("/", "_")
        target_license = out_dir / f"SOURCE_LICENSE_{repo_name}.txt"
        target_license.write_text(source_license.read_text(encoding="utf-8"), encoding="utf-8")
        license_copies.append(target_license.name)
    summary = {
        "data_kind": "combined_git_commit_patch_sft_only",
        "sources": sources,
        "train_examples": len(train_rows),
        "valid_examples": len(valid_rows),
        "examples": len(train_rows) + len(valid_rows),
        "license_copies": license_copies,
        "graded_agent_trajectories": 0,
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary
