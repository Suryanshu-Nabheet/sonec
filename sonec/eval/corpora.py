"""Open-source corpus sync — shallow clones for hard live agent work.

Default targets are small-to-medium public trees used as real workspaces
(not full VS Code/Bun monorepos, which are too large for laptop rollouts).
Full giant trees stay optional via YAML overrides.
"""

from __future__ import annotations

import json
import re
import subprocess
from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, Field

DEFAULT_CORPORA: list[dict[str, Any]] = [
    {
        "id": "vscode-extension-samples",
        "url": "https://github.com/microsoft/vscode-extension-samples.git",
        "ref": "ea85cf9019d7d777b666445e6988a712096e0cd9",
        "depth": 1,
        "license_spdx": "MIT",
        "license_path": "LICENSE",
        "notes": "Official VS Code extension samples — IDE agent surface",
    },
    {
        "id": "openai-codex",
        "url": "https://github.com/openai/codex.git",
        "ref": "8eb11e410dab255ba2cb9ab4545b73e4805a3e1a",
        "depth": 1,
        "license_spdx": "Apache-2.0",
        "license_path": "LICENSE",
        "notes": "OpenAI Codex CLI — agent CLI patterns",
    },
    {
        "id": "fastapi",
        "url": "https://github.com/fastapi/fastapi.git",
        "ref": "daed8bb9bb6b89cfff877aa7014fe82d6352add1",
        "depth": 1,
        "license_spdx": "MIT",
        "license_path": "LICENSE",
        "notes": "FastAPI — Python web framework and typed API patterns",
    },
    {
        "id": "pydantic",
        "url": "https://github.com/pydantic/pydantic.git",
        "ref": "9b7d695f1a77d838387f71b3051546bc5a7b918e",
        "depth": 1,
        "license_spdx": "MIT",
        "license_path": "LICENSE",
        "notes": "Pydantic — Python validation and typed model patterns",
    },
    {
        "id": "ruff",
        "url": "https://github.com/astral-sh/ruff.git",
        "ref": "a9021780829f902e04e3ab0f1991c66e1f09c220",
        "depth": 1,
        "license_spdx": "MIT",
        "license_path": "LICENSE",
        "notes": "Ruff — Rust tooling and Python lint rule patterns",
    },
    {
        "id": "oven-bun",
        "url": "https://github.com/oven-sh/bun.git",
        "ref": "main",
        "depth": 1,
        "sparse": ["docs", "test", "packages/bun-types"],
        "notes": "Bun runtime (sparse) — package/runtime patterns",
        "optional": True,
    },
]


class CorpusRepo(BaseModel):
    id: str
    url: str
    ref: str = "main"
    depth: int = 1
    license_spdx: str | None = None
    license_path: str = "LICENSE"
    sparse: list[str] = Field(default_factory=list)
    notes: str = ""
    optional: bool = False


class CorporaManifest(BaseModel):
    root: Path
    repos: list[CorpusRepo] = Field(default_factory=list)

    def path_for(self, repo_id: str) -> Path:
        return self.root / repo_id


def default_manifest(root: Path) -> CorporaManifest:
    return CorporaManifest(
        root=root,
        repos=[CorpusRepo.model_validate(item) for item in DEFAULT_CORPORA],
    )


def load_manifest(path: Path, *, root: Path) -> CorporaManifest:
    data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    repos = data.get("repos") or DEFAULT_CORPORA
    return CorporaManifest(
        root=Path(data.get("root") or root),
        repos=[CorpusRepo.model_validate(r) for r in repos],
    )


def write_default_yaml(path: Path) -> Path:
    payload = {
        "root": "corpora",
        "repos": DEFAULT_CORPORA,
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(yaml.safe_dump(payload, sort_keys=False), encoding="utf-8")
    return path


def _run(cmd: list[str], *, cwd: Path | None = None) -> None:
    subprocess.run(cmd, cwd=cwd, check=True, capture_output=True, text=True)


def _sync_metadata(repo: CorpusRepo, dest: Path, status: str) -> dict[str, Any]:
    revision = subprocess.run(
        ["git", "-C", str(dest), "rev-parse", "HEAD"],
        capture_output=True,
        text=True,
        check=False,
    )
    license_file = (dest / repo.license_path).resolve()
    try:
        license_file.relative_to(dest.resolve())
    except ValueError:
        license_file = dest / "__invalid_license_path__"
    license_text = license_file.read_text(encoding="utf-8", errors="replace") if license_file.is_file() else ""
    license_verified: bool | None = None
    if repo.license_spdx:
        markers = {"MIT": "MIT License", "Apache-2.0": "Apache License"}
        marker = markers.get(repo.license_spdx)
        license_verified = bool(marker and marker in license_text[:512])
    origin = subprocess.run(
        ["git", "-C", str(dest), "remote", "get-url", "origin"],
        capture_output=True,
        text=True,
        check=False,
    )
    cleanliness = subprocess.run(
        ["git", "-C", str(dest), "status", "--porcelain", "--untracked-files=all"],
        capture_output=True,
        text=True,
        check=False,
    )
    return {
        "id": repo.id,
        "status": status if license_verified is not False else "license_mismatch",
        "path": str(dest),
        "git_commit": revision.stdout.strip() if revision.returncode == 0 else None,
        "origin": origin.stdout.strip() if origin.returncode == 0 else None,
        "working_tree_clean": (
            cleanliness.returncode == 0 and not cleanliness.stdout.strip()
            if revision.returncode == 0
            else None
        ),
        "license_spdx_expected": repo.license_spdx,
        "license_path": repo.license_path if license_file.is_file() else None,
        "license_verified": license_verified,
    }


def sync_repo(repo: CorpusRepo, dest: Path, *, include_optional: bool = False) -> dict[str, Any]:
    if repo.optional and not include_optional:
        return {"id": repo.id, "status": "skipped_optional", "path": str(dest)}
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and (dest / ".git").exists():
        try:
            _run(["git", "fetch", "--depth", str(repo.depth), "origin", repo.ref], cwd=dest)
            _run(["git", "checkout", "--detach", "FETCH_HEAD"], cwd=dest)
            return _sync_metadata(repo, dest, "updated")
        except subprocess.CalledProcessError as exc:
            return {
                "id": repo.id,
                "status": "error",
                "path": str(dest),
                "error": (exc.stderr or str(exc))[:500],
            }
    try:
        pinned = bool(re.fullmatch(r"[0-9a-fA-F]{40}", repo.ref))
        if pinned:
            clone_args = ["git", "clone", "--depth", str(repo.depth), "--no-checkout"]
            if repo.sparse:
                clone_args.extend(["--filter=blob:none", "--sparse"])
            _run([*clone_args, repo.url, str(dest)])
            _run(["git", "fetch", "--depth", str(repo.depth), "origin", repo.ref], cwd=dest)
            _run(["git", "checkout", "--detach", "FETCH_HEAD"], cwd=dest)
            if repo.sparse:
                _run(["git", "sparse-checkout", "set", *repo.sparse], cwd=dest)
        else:
            cmd = [
                "git",
                "clone",
                "--depth",
                str(repo.depth),
                "--branch",
                repo.ref,
                repo.url,
                str(dest),
            ]
            if repo.sparse:
                cmd = [
                    "git",
                    "clone",
                    "--depth",
                    str(repo.depth),
                    "--filter=blob:none",
                    "--sparse",
                    "--branch",
                    repo.ref,
                    repo.url,
                    str(dest),
                ]
                _run(cmd)
                _run(["git", "sparse-checkout", "set", *repo.sparse], cwd=dest)
            else:
                _run(cmd)
        return _sync_metadata(repo, dest, "cloned")
    except subprocess.CalledProcessError as exc:
        return {
            "id": repo.id,
            "status": "error",
            "path": str(dest),
            "error": (exc.stderr or str(exc))[:500],
        }


def sync_all(
    manifest: CorporaManifest,
    *,
    include_optional: bool = False,
    only: list[str] | None = None,
) -> list[dict[str, Any]]:
    results: list[dict[str, Any]] = []
    for repo in manifest.repos:
        if only and repo.id not in only:
            continue
        results.append(
            sync_repo(
                repo,
                manifest.path_for(repo.id),
                include_optional=include_optional,
            )
        )
    status_path = manifest.root / "sync_status.json"
    status_path.parent.mkdir(parents=True, exist_ok=True)
    status_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    return results
