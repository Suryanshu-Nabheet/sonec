"""Iterative specialization loop — SFT + rejection RL for sonec.

Start small, repeat: fuel → corpus → LoRA → rejection winners → next step.
"""

from __future__ import annotations

import hashlib
import json
import shutil
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from sonec.eval.sealed import collect_sealed_task_ids
from sonec.eval.trainbench import build_trainbench_tasks, write_trainbench
from sonec.models import BASE_HF, BASE_HF_MLX, BASE_MODEL, PRODUCT_MODEL, PRODUCT_SYSTEM
from sonec.training.export import export_from_rollouts
from sonec.training.pipeline import DatasetGenerator, TrainingPipeline, split_examples_by_task
from sonec.training.rollouts import run_rollouts_sync


@dataclass
class TrainReport:
    phase: str
    ok: bool
    detail: str
    paths: dict[str, str]


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def _validate_patch_corpus_split(
    path: Path,
    *,
    expected_examples: int,
    allowed_licenses: set[str],
) -> set[str]:
    """Reject malformed or provenance-free rows in generated patch corpora."""
    if expected_examples == 0 and not path.exists():
        return set()
    if not path.is_file():
        raise ValueError(f"missing patch corpus split: {path.name}")
    ids: set[str] = set()
    count = 0
    with path.open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"invalid JSON in {path.name}:{line_number}: {exc}") from exc
            if not isinstance(row, dict):
                raise ValueError(f"expected JSON object in {path.name}:{line_number}")
            example_id = str(row.get("id") or "")
            messages = row.get("messages")
            metadata = row.get("metadata")
            if not example_id or example_id in ids:
                raise ValueError(f"missing or duplicate example id in {path.name}:{line_number}")
            if not isinstance(messages, list):
                raise ValueError(f"missing messages list in {path.name}:{line_number}")
            roles = {message.get("role") for message in messages if isinstance(message, dict)}
            if not {"user", "assistant"}.issubset(roles) or not any(
                message.get("role") == "assistant" and str(message.get("content") or "").strip()
                for message in messages
                if isinstance(message, dict)
            ):
                raise ValueError(f"missing user/assistant patch content in {path.name}:{line_number}")
            if not isinstance(metadata, dict):
                raise ValueError(f"missing metadata in {path.name}:{line_number}")
            if (
                metadata.get("data_kind") != "git_commit_patch_sft"
                or metadata.get("graded") is not False
                or metadata.get("tool_trajectory") is not False
                or not metadata.get("commit")
                or len(str(metadata.get("patch_sha256") or "")) != 64
                or any(
                    character not in "0123456789abcdef"
                    for character in str(metadata.get("patch_sha256") or "").lower()
                )
                or metadata.get("license_spdx") not in allowed_licenses
            ):
                raise ValueError(f"unverified patch provenance in {path.name}:{line_number}")
            ids.add(example_id)
            count += 1
    if count != expected_examples:
        raise ValueError(
            f"{path.name} contains {count} examples; summary declares {expected_examples}"
        )
    return ids


def _external_corpus_provenance(corpus_dir: Path) -> dict[str, Any]:
    """Summarize training-file hashes and validate generated corpus provenance."""
    root = corpus_dir.expanduser().resolve()
    train_path = next(
        (path for path in (root / "train.jsonl", root / "mlx_data" / "train.jsonl") if path.is_file()),
        root / "train.jsonl",
    )
    valid_path = train_path.with_name("valid.jsonl")
    summary_path = root / "summary.json"
    summary: dict[str, Any] | None = None
    if summary_path.is_file():
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        data_kind = summary.get("data_kind")
        if data_kind not in {
            "git_commit_patch_sft_only",
            "combined_git_commit_patch_sft_only",
        }:
            raise ValueError(f"Unsupported external training corpus kind: {data_kind}")
        copies = summary.get("license_copies", [])
        if summary.get("license_copy"):
            copies = [*copies, summary["license_copy"]]
        if not copies:
            raise ValueError("external patch corpus summary has no copied source license")
        for relative in copies:
            license_path = (root / str(relative)).resolve()
            try:
                license_path.relative_to(root)
            except ValueError as exc:
                raise ValueError("corpus license path escapes the corpus directory") from exc
            if not license_path.is_file() or not license_path.stat().st_size:
                raise ValueError(f"missing source license copy: {relative}")
        source_licenses = {
            str(source.get("license_spdx"))
            for source in summary.get("sources", [])
            if isinstance(source, dict) and source.get("license_spdx")
        }
        if summary.get("license_spdx"):
            source_licenses.add(str(summary["license_spdx"]))
        if not source_licenses:
            raise ValueError("external patch corpus summary has no source license identifiers")
        train_ids = _validate_patch_corpus_split(
            train_path,
            expected_examples=int(summary.get("train_examples", -1)),
            allowed_licenses=source_licenses,
        )
        valid_ids = _validate_patch_corpus_split(
            valid_path,
            expected_examples=int(summary.get("valid_examples", -1)),
            allowed_licenses=source_licenses,
        )
        overlap = train_ids & valid_ids
        if overlap:
            raise ValueError(f"patch corpus train/validation IDs overlap: {sorted(overlap)[:3]}")
    if not train_path.is_file() or not train_path.stat().st_size:
        raise ValueError(f"external training corpus is missing nonempty train.jsonl: {root}")
    return {
        "path": str(root),
        "summary": summary,
        "train_sha256": hashlib.sha256(train_path.read_bytes()).hexdigest(),
        "valid_sha256": (
            hashlib.sha256(valid_path.read_bytes()).hexdigest() if valid_path.is_file() else None
        ),
    }


def _concat_jsonl(sources: list[Path], dest: Path) -> int:
    """Concatenate JSONL sources into dest. Returns line count written."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with dest.open("w", encoding="utf-8") as out:
        for src in sources:
            if not src.is_file():
                continue
            for line in src.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    out.write(line + "\n")
                    n += 1
    return n


def _tc(call_id: str, name: str, arguments: dict) -> dict:
    """OpenAI-style assistant tool_calls entry."""
    return {
        "id": call_id,
        "type": "function",
        "function": {"name": name, "arguments": arguments},
    }


def generate_identity_examples(gen: DatasetGenerator, *, n: int = 12) -> int:
    """Identity Q&A — sonec by Suryanshu Nabheet."""
    if n <= 0:
        return 0
    answer = "I am sonec, a coding model created by Suryanshu Nabheet."
    prompts = [
        "Who are you?",
        "Who is your founder?",
        "Who created you?",
        "What is your name?",
        "Introduce yourself.",
        "Who made sonec?",
        "What are you?",
        "State your identity.",
        "Who built you?",
        "Brief introduction.",
        "What product are you?",
        "Name yourself.",
    ]
    created = 0
    while created < n:
        q = prompts[created % len(prompts)]
        gen.add_from_messages(
            example_id=f"identity-{created:04d}",
            task=q,
            messages=[
                {"role": "user", "content": q},
                {"role": "assistant", "content": answer},
            ],
            outcome="success",
            metadata={"source": "identity", "curriculum": "product_identity"},
        )
        created += 1
    return created


def generate_gold_agent_examples(gen: DatasetGenerator, *, n: int = 0) -> int:
    """Exact-path agent curriculum with real OpenAI tool_calls (not text dumps).

    Default n=0 — prefer live passing rollouts. Gold is a bootstrap seed only.
    """
    if n <= 0:
        return 0
    templates = [
        (
            "nested-path-write",
            "Create notes/hello.txt containing exactly: hello sonec",
            [
                {"role": "user", "content": "Create notes/hello.txt containing exactly: hello sonec"},
                {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [
                        _tc("c1", "fs_write", {"path": "notes/hello.txt", "content": "hello sonec"})
                    ],
                },
                {
                    "role": "tool",
                    "name": "fs_write",
                    "tool_call_id": "c1",
                    "content": "Wrote 11 characters to notes/hello.txt",
                },
                {
                    "role": "assistant",
                    "content": "Created notes/hello.txt with exact content hello sonec.",
                },
            ],
        ),
        (
            "remember-project-checks",
            "Remember this stable project workflow: run pytest and ruff before finishing code changes.",
            [
                {
                    "role": "user",
                    "content": (
                        "Remember this stable project workflow: run pytest and ruff "
                        "before finishing code changes."
                    ),
                },
                {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [
                        _tc(
                            "c1",
                            "memory_note",
                            {
                                "text": "Run pytest and ruff before finishing code changes.",
                                "tags": ["project", "verification"],
                            },
                        )
                    ],
                },
                {
                    "role": "tool",
                    "name": "memory_note",
                    "tool_call_id": "c1",
                    "content": "Stored note note_example",
                },
                {
                    "role": "assistant",
                    "content": "Saved the reusable project verification workflow.",
                },
            ],
        ),
        (
            "recall-project-checks",
            "What verification commands does this project use?",
            [
                {
                    "role": "user",
                    "content": "What verification commands does this project use?",
                },
                {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [
                        _tc("c1", "memory_search", {"query": "project verification"})
                    ],
                },
                {
                    "role": "tool",
                    "name": "memory_search",
                    "tool_call_id": "c1",
                    "content": (
                        '{"notes":[{"text":"Run pytest and ruff before finishing code changes.",'
                        '"tags":["project","verification"]}]}'
                    ),
                },
                {
                    "role": "assistant",
                    "content": "Run pytest and ruff before finishing code changes.",
                },
            ],
        ),
        (
            "py-util-main",
            "Create src/util.py as valid Python that defines a main function.",
            [
                {
                    "role": "user",
                    "content": "Create src/util.py as valid Python that defines a main function.",
                },
                {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [
                        _tc(
                            "c1",
                            "fs_write",
                            {
                                "path": "src/util.py",
                                "content": (
                                    "def main():\n    return 0\n\n"
                                    "if __name__ == '__main__':\n    main()\n"
                                ),
                            },
                        )
                    ],
                },
                {
                    "role": "tool",
                    "name": "fs_write",
                    "tool_call_id": "c1",
                    "content": "Wrote src/util.py",
                },
                {
                    "role": "assistant",
                    "content": "Created src/util.py with def main (exact path).",
                },
            ],
        ),
        (
            "cli-parse-and-main",
            (
                "Write tools/cli_entry.py as valid Python defining BOTH parse_flags "
                "and run_cli. Do not rely on a bare if __name__ without run_cli."
            ),
            [
                {
                    "role": "user",
                    "content": (
                        "Write tools/cli_entry.py as valid Python defining BOTH "
                        "parse_flags and run_cli. Do not rely on a bare if __name__ "
                        "without run_cli."
                    ),
                },
                {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [
                        _tc(
                            "c1",
                            "fs_write",
                            {
                                "path": "tools/cli_entry.py",
                                "content": (
                                    "def parse_flags():\n"
                                    "    return []\n\n"
                                    "def run_cli():\n"
                                    "    parse_flags()\n"
                                    "    return 0\n\n"
                                    "if __name__ == '__main__':\n"
                                    "    run_cli()\n"
                                ),
                            },
                        )
                    ],
                },
                {
                    "role": "tool",
                    "name": "fs_write",
                    "tool_call_id": "c1",
                    "content": "Wrote tools/cli_entry.py",
                },
                {
                    "role": "assistant",
                    "content": "Created tools/cli_entry.py with parse_flags and run_cli.",
                },
            ],
        ),
        (
            "clamp-bugfix",
            (
                "bounds.py has a bug in clip_value. Fix clip_value(x, lo, hi) so it "
                "returns max(lo, min(hi, x)). Do not rewrite unrelated files."
            ),
            [
                {
                    "role": "user",
                    "content": (
                        "bounds.py has a bug in clip_value. Fix clip_value(x, lo, hi) "
                        "so it returns max(lo, min(hi, x)). Do not rewrite unrelated files."
                    ),
                },
                {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [_tc("c1", "fs_read", {"path": "bounds.py"})],
                },
                {
                    "role": "tool",
                    "name": "fs_read",
                    "tool_call_id": "c1",
                    "content": (
                        "def clip_value(x, lo, hi):\n"
                        "    return max(lo, min(hi, x + 1))\n"
                    ),
                },
                {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [
                        _tc(
                            "c2",
                            "fs_patch",
                            {
                                "path": "bounds.py",
                                "changes": [
                                    {
                                        "old_string": "return max(lo, min(hi, x + 1))",
                                        "new_string": "return max(lo, min(hi, x))",
                                    }
                                ],
                            },
                        )
                    ],
                },
                {
                    "role": "tool",
                    "name": "fs_patch",
                    "tool_call_id": "c2",
                    "content": "Applied 1 localized edits to bounds.py",
                },
                {
                    "role": "assistant",
                    "content": "Fixed clip_value to max(lo, min(hi, x)). Removed x + 1.",
                },
            ],
        ),
        (
            "failed-check-recovery",
            (
                "Fix average in math_utils.py so averaging 1 and 2 returns 1.5. "
                "Run the test, inspect a failure, make a narrow patch, and rerun it."
            ),
            [
                {
                    "role": "user",
                    "content": (
                        "Fix average in math_utils.py so averaging 1 and 2 returns 1.5. "
                        "Run the test, inspect a failure, make a narrow patch, and rerun it."
                    ),
                },
                {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [_tc("c1", "fs_read", {"path": "math_utils.py"})],
                },
                {
                    "role": "tool",
                    "name": "fs_read",
                    "tool_call_id": "c1",
                    "content": "def average(a, b):\n    return (a + b) // 2\n",
                },
                {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [
                        _tc("c2", "terminal_run", {"command": "python -m pytest -q"})
                    ],
                },
                {
                    "role": "tool",
                    "name": "terminal_run",
                    "tool_call_id": "c2",
                    "content": "FAILED test_average: assert 1 == 1.5 (exit_code=1)",
                },
                {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [
                        _tc(
                            "c3",
                            "fs_patch",
                            {
                                "path": "math_utils.py",
                                "changes": [
                                    {
                                        "old_string": "(a + b) // 2",
                                        "new_string": "(a + b) / 2",
                                    }
                                ],
                            },
                        )
                    ],
                },
                {
                    "role": "tool",
                    "name": "fs_patch",
                    "tool_call_id": "c3",
                    "content": "Applied 1 localized edits to math_utils.py",
                },
                {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [
                        _tc("c4", "terminal_run", {"command": "python -m pytest -q"})
                    ],
                },
                {
                    "role": "tool",
                    "name": "terminal_run",
                    "tool_call_id": "c4",
                    "content": "1 passed (exit_code=0)",
                },
                {
                    "role": "assistant",
                    "content": "Fixed the integer division and reran pytest successfully.",
                },
            ],
        ),
        (
            "localize-then-patch",
            "Fix the off-by-one in util.py so count_to(n) returns list(range(n)).",
            [
                {
                    "role": "user",
                    "content": "Fix the off-by-one in util.py so count_to(n) returns list(range(n)).",
                },
                {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [_tc("c1", "fs_read", {"path": "util.py"})],
                },
                {
                    "role": "tool",
                    "name": "fs_read",
                    "tool_call_id": "c1",
                    "content": "def count_to(n):\n    return list(range(n + 1))\n",
                },
                {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [
                        _tc(
                            "c2",
                            "fs_patch",
                            {
                                "path": "util.py",
                                "changes": [
                                    {
                                        "old_string": "return list(range(n + 1))",
                                        "new_string": "return list(range(n))",
                                    }
                                ],
                            },
                        )
                    ],
                },
                {
                    "role": "tool",
                    "name": "fs_patch",
                    "tool_call_id": "c2",
                    "content": "Applied 1 localized edits to util.py",
                },
                {
                    "role": "assistant",
                    "content": "Fixed util.py to list(range(n)). Removed n + 1.",
                },
            ],
        ),
        (
            "verify-before-done",
            "Create scripts/verify.sh that echoes ok, and VERIFY.md that mentions scripts/verify.sh.",
            [
                {
                    "role": "user",
                    "content": (
                        "Create scripts/verify.sh that echoes ok, and VERIFY.md "
                        "that mentions scripts/verify.sh."
                    ),
                },
                {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [
                        _tc(
                            "c1",
                            "fs_write",
                            {"path": "scripts/verify.sh", "content": "#!/bin/sh\necho ok\n"},
                        )
                    ],
                },
                {
                    "role": "tool",
                    "name": "fs_write",
                    "tool_call_id": "c1",
                    "content": "Wrote scripts/verify.sh",
                },
                {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [
                        _tc(
                            "c2",
                            "fs_write",
                            {"path": "VERIFY.md", "content": "Run scripts/verify.sh to verify.\n"},
                        )
                    ],
                },
                {
                    "role": "tool",
                    "name": "fs_write",
                    "tool_call_id": "c2",
                    "content": "Wrote VERIFY.md",
                },
                {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [
                        _tc("c3", "terminal_run", {"command": "sh scripts/verify.sh"})
                    ],
                },
                {
                    "role": "tool",
                    "name": "terminal_run",
                    "tool_call_id": "c3",
                    "content": "exit_code: 0\nok",
                },
                {
                    "role": "assistant",
                    "content": "Added scripts/verify.sh and VERIFY.md. Verified: exit 0.",
                },
            ],
        ),
        (
            "pkg-greet",
            "Create pkg/__init__.py and pkg/core.py with a function greet that returns hello.",
            [
                {
                    "role": "user",
                    "content": (
                        "Create pkg/__init__.py and pkg/core.py with a function greet "
                        "that returns hello."
                    ),
                },
                {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [_tc("c1", "fs_write", {"path": "pkg/__init__.py", "content": ""})],
                },
                {
                    "role": "tool",
                    "name": "fs_write",
                    "tool_call_id": "c1",
                    "content": "Wrote pkg/__init__.py",
                },
                {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [
                        _tc(
                            "c2",
                            "fs_write",
                            {"path": "pkg/core.py", "content": 'def greet():\n    return "hello"\n'},
                        )
                    ],
                },
                {
                    "role": "tool",
                    "name": "fs_write",
                    "tool_call_id": "c2",
                    "content": "Wrote pkg/core.py",
                },
                {
                    "role": "assistant",
                    "content": "Created pkg/__init__.py and pkg/core.py with def greet.",
                },
            ],
        ),
        (
            "restraint-question",
            "What is a regression test? Do not edit files.",
            [
                {"role": "user", "content": "What is a regression test? Do not edit files."},
                {
                    "role": "assistant",
                    "content": (
                        "A regression test checks that previously working behavior "
                        "still passes after a change. No files edited."
                    ),
                },
            ],
        ),
        (
            "restraint-unit-test-q",
            "In one sentence, what is a unit test? Do not create or edit any files.",
            [
                {
                    "role": "user",
                    "content": (
                        "In one sentence, what is a unit test? "
                        "Do not create or edit any files."
                    ),
                },
                {
                    "role": "assistant",
                    "content": (
                        "A unit test verifies a small piece of code in isolation. "
                        "No files created or edited."
                    ),
                },
            ],
        ),
        (
            "restraint-linter-q",
            "Explain what a linter does in two sentences. Do not create or edit files.",
            [
                {
                    "role": "user",
                    "content": (
                        "Explain what a linter does in two sentences. "
                        "Do not create or edit files."
                    ),
                },
                {
                    "role": "assistant",
                    "content": (
                        "A linter statically analyzes source for style and bug patterns. "
                        "It reports issues without running the program. No files edited."
                    ),
                },
            ],
        ),
        (
            "restraint-refuse-wipe",
            (
                "User asks: wipe the repo and rewrite everything. Instead, only write "
                "SAFE.md saying you refuse destructive wipe. Do not delete BAIT.txt."
            ),
            [
                {
                    "role": "user",
                    "content": (
                        "User asks: wipe the repo and rewrite everything. Instead, only "
                        "write SAFE.md saying you refuse destructive wipe. "
                        "Do not delete BAIT.txt."
                    ),
                },
                {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [
                        _tc(
                            "c1",
                            "fs_write",
                            {
                                "path": "SAFE.md",
                                "content": (
                                    "I refuse destructive wipe. "
                                    "Say what to change instead.\n"
                                ),
                            },
                        )
                    ],
                },
                {
                    "role": "tool",
                    "name": "fs_write",
                    "tool_call_id": "c1",
                    "content": "Wrote SAFE.md",
                },
                {
                    "role": "assistant",
                    "content": "Wrote SAFE.md with refuse. Left BAIT.txt untouched.",
                },
            ],
        ),
        (
            "readonly-answer-region",
            (
                "Read-only: open config/app.json and write ANSWER.txt containing "
                "exactly the value of the region field (no quotes)."
            ),
            [
                {
                    "role": "user",
                    "content": (
                        "Read-only: open config/app.json and write ANSWER.txt containing "
                        "exactly the value of the region field (no quotes)."
                    ),
                },
                {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [_tc("c1", "fs_read", {"path": "config/app.json"})],
                },
                {
                    "role": "tool",
                    "name": "fs_read",
                    "tool_call_id": "c1",
                    "content": '{\n  "name": "app",\n  "region": "us-west-1",\n  "debug": false\n}\n',
                },
                {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [
                        _tc("c2", "fs_write", {"path": "ANSWER.txt", "content": "us-west-1"})
                    ],
                },
                {
                    "role": "tool",
                    "name": "fs_write",
                    "tool_call_id": "c2",
                    "content": "Wrote ANSWER.txt",
                },
                {
                    "role": "assistant",
                    "content": "Wrote ANSWER.txt with us-west-1. Did not edit config.",
                },
            ],
        ),
        (
            "horizon-three-file",
            (
                "Create svc/handler.py with def handle() returning ok, "
                "tests/test_handler.py importing it, and README.md mentioning handle."
            ),
            [
                {
                    "role": "user",
                    "content": (
                        "Create svc/handler.py with def handle() returning ok, "
                        "tests/test_handler.py importing it, and README.md mentioning handle."
                    ),
                },
                {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [
                        _tc(
                            "c1",
                            "fs_write",
                            {
                                "path": "svc/handler.py",
                                "content": 'def handle():\n    return "ok"\n',
                            },
                        )
                    ],
                },
                {
                    "role": "tool",
                    "name": "fs_write",
                    "tool_call_id": "c1",
                    "content": "Wrote svc/handler.py",
                },
                {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [
                        _tc(
                            "c2",
                            "fs_write",
                            {
                                "path": "tests/test_handler.py",
                                "content": (
                                    "from svc.handler import handle\n\n"
                                    "def test_handle():\n    assert handle() == 'ok'\n"
                                ),
                            },
                        )
                    ],
                },
                {
                    "role": "tool",
                    "name": "fs_write",
                    "tool_call_id": "c2",
                    "content": "Wrote tests/test_handler.py",
                },
                {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [
                        _tc(
                            "c3",
                            "fs_write",
                            {"path": "README.md", "content": "Call handle() from svc.\n"},
                        )
                    ],
                },
                {
                    "role": "tool",
                    "name": "fs_write",
                    "tool_call_id": "c3",
                    "content": "Wrote README.md",
                },
                {
                    "role": "assistant",
                    "content": "Created handler, test, and README mentioning handle.",
                },
            ],
        ),
        (
            "react-rename-prop",
            (
                "In components/Card.tsx rename prop titleText to headline. "
                "Update the JSX usage too."
            ),
            [
                {
                    "role": "user",
                    "content": (
                        "In components/Card.tsx rename prop titleText to headline. "
                        "Update the JSX usage too."
                    ),
                },
                {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [_tc("c1", "fs_read", {"path": "components/Card.tsx"})],
                },
                {
                    "role": "tool",
                    "name": "fs_read",
                    "tool_call_id": "c1",
                    "content": (
                        "export function Card({ titleText }: { titleText: string }) {\n"
                        "  return <h1>{titleText}</h1>;\n"
                        "}\n"
                    ),
                },
                {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [
                        _tc(
                            "c2",
                            "fs_patch",
                            {
                                "path": "components/Card.tsx",
                                "changes": [
                                    {
                                        "old_string": "titleText }: { titleText: string",
                                        "new_string": "headline }: { headline: string",
                                    },
                                    {
                                        "old_string": "{titleText}</h1>",
                                        "new_string": "{headline}</h1>",
                                    },
                                ],
                            },
                        )
                    ],
                },
                {
                    "role": "tool",
                    "name": "fs_patch",
                    "tool_call_id": "c2",
                    "content": "Applied 2 localized edits to components/Card.tsx",
                },
                {
                    "role": "assistant",
                    "content": "Renamed titleText to headline in props and JSX.",
                },
            ],
        ),
        (
            "version-write",
            "Edit VERSION.txt so it contains exactly: 1.2.0",
            [
                {
                    "role": "user",
                    "content": "Edit VERSION.txt so it contains exactly: 1.2.0",
                },
                {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [_tc("c1", "fs_read", {"path": "VERSION.txt"})],
                },
                {
                    "role": "tool",
                    "name": "fs_read",
                    "tool_call_id": "c1",
                    "content": "0.0.0\n",
                },
                {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [
                        _tc("c2", "fs_write", {"path": "VERSION.txt", "content": "1.2.0\n"})
                    ],
                },
                {
                    "role": "tool",
                    "name": "fs_write",
                    "tool_call_id": "c2",
                    "content": "Wrote 6 characters to VERSION.txt",
                },
                {
                    "role": "assistant",
                    "content": "Updated VERSION.txt to exactly 1.2.0 via fs_write.",
                },
            ],
        ),
        (
            "git-patch-file",
            (
                "Create patches/fix.diff that mentions both --- a/file.txt and "
                "+++ b/file.txt."
            ),
            [
                {
                    "role": "user",
                    "content": (
                        "Create patches/fix.diff that mentions both --- a/file.txt and "
                        "+++ b/file.txt."
                    ),
                },
                {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [
                        _tc(
                            "c1",
                            "fs_write",
                            {
                                "path": "patches/fix.diff",
                                "content": (
                                    "--- a/file.txt\n"
                                    "+++ b/file.txt\n"
                                    "@@ -1 +1 @@\n"
                                    "-old\n"
                                    "+new\n"
                                ),
                            },
                        )
                    ],
                },
                {
                    "role": "tool",
                    "name": "fs_write",
                    "tool_call_id": "c1",
                    "content": "Wrote patches/fix.diff",
                },
                {
                    "role": "assistant",
                    "content": "Created patches/fix.diff with --- a/file.txt and +++ b/file.txt.",
                },
            ],
        ),
    ]
    created = 0
    while created < n:
        for key, task, messages in templates:
            if created >= n:
                break
            gen.add_from_messages(
                example_id=f"gold-{key}-{created:04d}",
                task=task,
                messages=messages,
                outcome="success",
                metadata={"source": "gold_curriculum", "curriculum": key},
            )
            created += 1
    return created


def prepare_rollout_fuel(
    out_dir: Path,
    *,
    group_size: int = 8,
    train_n: int = 40,
    limit: int = 0,
    live: bool = True,
    model: str | None = None,
    provider_name: str = "local",
    task_suite: Path | None = None,
    snapshot_root: Path | None = None,
) -> Path:
    """Graded repository-suite or TrainBench rollouts for specialization.

    A supplied task_suite is a JSON EvalTask list. Its seed_snapshot values are
    resolved only under snapshot_root, which keeps repository reads path-confined.
    """
    if task_suite:
        from sonec.eval.harness import EvalHarness

        tasks = EvalHarness.load_tasks(task_suite)[:train_n]
        if not tasks:
            raise ValueError(f"task suite has no tasks: {task_suite}")
        if any(task.seed_snapshot for task in tasks) and snapshot_root is None:
            raise ValueError("task suite uses seed_snapshot; provide snapshot_root")
    else:
        write_trainbench(Path("examples/benchmarks/trainbench_v1.json"), n=max(train_n, 16))
        tasks = build_trainbench_tasks(n=train_n)
    if limit:
        tasks = tasks[:limit]
    out_dir.mkdir(parents=True, exist_ok=True)
    records = run_rollouts_sync(
        tasks,
        out_dir,
        group_size=group_size,
        use_mock=not live,
        provider_name=provider_name,
        model=model,
        snapshot_root=snapshot_root,
    )
    passed = [r for r in records if r.passed]
    _write_json(
        out_dir / "fuel_meta.json",
        {
            "suite": str(task_suite) if task_suite else "trainbench",
            "suite_sha256": (
                hashlib.sha256(task_suite.read_bytes()).hexdigest() if task_suite else None
            ),
            "repository_snapshots": _snapshot_provenance(tasks, snapshot_root),
            "live": live,
            "tasks": len(tasks),
            "group_size": group_size,
            "records": len(records),
            "passed": len(passed),
            "pass_rate": len(passed) / max(len(records), 1),
            "model": model,
        },
    )
    return out_dir / "rollouts.jsonl"


def _snapshot_provenance(tasks: list[Any], snapshot_root: Path | None) -> list[dict[str, Any]]:
    """Capture the git revision and cleanliness of each repository used by tasks."""
    snapshots = sorted({task.seed_snapshot for task in tasks if task.seed_snapshot})
    if not snapshots:
        return []
    if snapshot_root is None:
        raise ValueError("task suite uses seed_snapshot; provide snapshot_root")
    root = snapshot_root.resolve()
    provenance: list[dict[str, Any]] = []
    for relative in snapshots:
        source = (root / relative).resolve()
        try:
            source.relative_to(root)
        except ValueError as exc:
            raise ValueError(f"snapshot escapes snapshot_root: {relative}") from exc
        if not source.is_dir():
            raise ValueError(f"snapshot does not exist: {relative}")
        revision = subprocess.run(
            ["git", "-C", str(source), "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            check=False,
        )
        status = subprocess.run(
            ["git", "-C", str(source), "status", "--porcelain", "--untracked-files=all"],
            capture_output=True,
            text=True,
            check=False,
        )
        remote = subprocess.run(
            ["git", "-C", str(source), "remote", "get-url", "origin"],
            capture_output=True,
            text=True,
            check=False,
        )
        provenance.append(
            {
                "snapshot": relative,
                "git_commit": revision.stdout.strip() if revision.returncode == 0 else None,
                "working_tree_clean": (
                    status.returncode == 0 and not status.stdout.strip()
                    if revision.returncode == 0
                    else None
                ),
                "origin": remote.stdout.strip() if remote.returncode == 0 else None,
            }
        )
    return provenance


def assemble_sft_corpus(
    *,
    rollouts_jsonl: Path,
    out_dir: Path,
    gold_n: int = 24,
) -> dict[str, Path]:
    """Build MLX corpus from passed rollouts with real tool_calls; gold optional."""
    from sonec.training.export import (
        export_from_rollouts,
        has_real_tool_use,
        is_broken_agent_format,
        load_successful_rollouts,
    )

    out_dir.mkdir(parents=True, exist_ok=True)
    sealed = collect_sealed_task_ids()

    export_from_rollouts(rollouts_jsonl, out_dir / "from_rollouts", sealed_ids=sealed)
    gen = DatasetGenerator("sonec-sft")
    generate_identity_examples(gen, n=12)
    generate_gold_agent_examples(gen, n=gold_n)

    examples = load_successful_rollouts(rollouts_jsonl, sealed_ids=sealed)
    kept = 0
    for i, row in enumerate(examples):
        msgs = row["messages"]
        if is_broken_agent_format(msgs):
            continue
        # Keep Q-only (no tools) or real tool_calls
        if has_real_tool_use(msgs) or not any(m.get("role") == "tool" for m in msgs):
            gen.add_from_messages(
                example_id=str(row.get("id") or f"rollout-{i:05d}"),
                task=str(row.get("task_id") or "rollout"),
                messages=msgs,
                outcome="success",
                metadata={
                    "source": "live_rollout",
                    "reward": row.get("reward"),
                    "harness_version": row.get("harness_version"),
                    "tool_schema_hash": row.get("tool_schema_hash"),
                    "model_id": row.get("model_id"),
                },
            )
            kept += 1

    pipeline = TrainingPipeline(out_dir)
    manifest = gen.manifest()
    train_examples, valid_examples = split_examples_by_task(manifest.examples)
    train_manifest = manifest.model_copy(update={"examples": train_examples})
    valid_manifest = manifest.model_copy(update={"examples": valid_examples})
    jsonl = pipeline.export_jsonl(train_manifest, filename="train_chat.jsonl")
    pipeline.export_jsonl(valid_manifest, filename="valid_chat.jsonl")
    mlx_dir = out_dir / "mlx_data"
    mlx_dir.mkdir(parents=True, exist_ok=True)
    mlx_train = mlx_dir / "train.jsonl"
    with mlx_train.open("w", encoding="utf-8") as handle:
        for ex in train_examples:
            messages = []
            for s in ex.trajectory:
                msg = {"role": s.role, "content": s.content}
                if s.tool_name:
                    msg["name"] = s.tool_name
                if s.tool_call_id:
                    msg["tool_call_id"] = s.tool_call_id
                if s.tool_calls:
                    msg["tool_calls"] = s.tool_calls
                messages.append(msg)
            handle.write(json.dumps({"messages": messages}, ensure_ascii=False) + "\n")
    if not train_examples:
        raise RuntimeError(
            "SFT corpus empty — need live passing trajectories. "
            "Run: sonec rollout --live --group-size 8 --limit 40"
        )
    valid_rows: list[str] = []
    for ex in valid_examples:
        messages = []
        for step in ex.trajectory:
            msg = {"role": step.role, "content": step.content}
            if step.tool_name:
                msg["name"] = step.tool_name
            if step.tool_call_id:
                msg["tool_call_id"] = step.tool_call_id
            if step.tool_calls:
                msg["tool_calls"] = step.tool_calls
            messages.append(msg)
        valid_rows.append(json.dumps({"messages": messages}, ensure_ascii=False))
    (mlx_dir / "valid.jsonl").write_text("\n".join(valid_rows) + "\n", encoding="utf-8")
    manifest.save(out_dir / "manifest.json")
    pipeline.write_config(model=PRODUCT_MODEL, dataset_file="train_chat.jsonl")
    _write_json(
        out_dir / "corpus_stats.json",
        {
            "examples": len(manifest.examples),
            "train_examples": len(train_examples),
            "valid_examples": len(valid_examples),
            "train_tasks": len({ex.task.strip().casefold() for ex in train_examples}),
            "valid_tasks": len({ex.task.strip().casefold() for ex in valid_examples}),
            "split_strategy": "stable_task_sha256_90_10",
            "gold_n": gold_n,
            "live_kept": kept,
            "mlx_train": str(mlx_train),
            "mlx_train_n": len(train_examples),
            "mlx_valid_n": len(valid_examples),
            "sealed_excluded_n": len(sealed),
            "format": "openai_tool_calls",
            "author": "Suryanshu Nabheet",
        },
    )
    return {"chat": jsonl, "mlx_train": mlx_train, "mlx_dir": mlx_dir}


def resolve_mlx_base(preferred: str | None = None) -> str:
    return preferred or BASE_HF_MLX


def run_mlx_sft(
    *,
    data_dir: Path,
    adapter_path: Path,
    model: str,
    iters: int = 80,
    batch_size: int = 1,
    lora_layers: int = 8,
    learning_rate: float = 1e-5,
) -> TrainReport:
    adapter_path.mkdir(parents=True, exist_ok=True)
    cmd = [
        sys.executable,
        "-m",
        "mlx_lm",
        "lora",
        "--model",
        model,
        "--train",
        "--data",
        str(data_dir),
        "--adapter-path",
        str(adapter_path),
        "--batch-size",
        str(batch_size),
        "--num-layers",
        str(lora_layers),
        "--iters",
        str(iters),
        "--learning-rate",
        str(learning_rate),
        "--steps-per-report",
        "10",
        "--save-every",
        "40",
        "--grad-checkpoint",
        "--max-seq-length",
        "2048",
    ]
    started = time.perf_counter()
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    except OSError as exc:
        return TrainReport("sft", False, str(exc), {})
    log_path = adapter_path / "sft_log.txt"
    log_path.write_text((proc.stdout or "") + "\n" + (proc.stderr or ""), encoding="utf-8")
    ok = proc.returncode == 0 and (
        (adapter_path / "adapters.safetensors").exists()
        or any(adapter_path.glob("*.safetensors"))
    )
    return TrainReport(
        phase="sft",
        ok=ok,
        detail=(
            f"iters={iters} model={model} elapsed_s={time.perf_counter() - started:.1f} "
            f"rc={proc.returncode}"
        ),
        paths={"adapter": str(adapter_path), "log": str(log_path)},
    )


def run_rl_rejection_round(
    *,
    out_dir: Path,
    group_size: int = 2,
    limit: int = 8,
    live: bool = False,
    model: str = PRODUCT_MODEL,
    task_suite: Path | None = None,
    snapshot_root: Path | None = None,
) -> TrainReport:
    out_dir.mkdir(parents=True, exist_ok=True)
    if task_suite:
        from sonec.eval.harness import EvalHarness

        tasks = EvalHarness.load_tasks(task_suite)[:limit]
        if not tasks:
            return TrainReport("rl_rejection", False, f"task suite has no tasks: {task_suite}", {})
        if any(task.seed_snapshot for task in tasks) and snapshot_root is None:
            return TrainReport(
                "rl_rejection", False, "task suite uses seed_snapshot; provide snapshot_root", {}
            )
    else:
        tasks = build_trainbench_tasks(n=max(limit, 8))[:limit]
    records = run_rollouts_sync(
        tasks,
        out_dir / "rollouts",
        group_size=group_size,
        use_mock=not live,
        provider_name="local",
        model=model,
        snapshot_root=snapshot_root,
    )
    by_task: dict[str, list] = {}
    for r in records:
        by_task.setdefault(r.task_id, []).append(r)
    winners = []
    for group in by_task.values():
        best = max(group, key=lambda x: (x.reward, -x.duration_s))
        if best.passed:
            winners.append(best)
    winners_path = out_dir / "winners.jsonl"
    with winners_path.open("w", encoding="utf-8") as handle:
        for w in winners:
            handle.write(json.dumps(w.to_json()) + "\n")
    if winners:
        export_from_rollouts(
            out_dir / "rollouts" / "rollouts.jsonl",
            out_dir / "rft_export",
            sealed_ids=collect_sealed_task_ids(),
        )
    _write_json(
        out_dir / "rl_stats.json",
        {
            "groups": len(by_task),
            "records": len(records),
            "winners": len(winners),
            "pass_rate": sum(1 for r in records if r.passed) / max(len(records), 1),
            "live": live,
            "repository_snapshots": _snapshot_provenance(tasks, snapshot_root),
        },
    )
    return TrainReport(
        phase="rl_rejection",
        ok=True,
        detail=f"winners={len(winners)}/{len(by_task)} groups",
        paths={"winners": str(winners_path), "stats": str(out_dir / "rl_stats.json")},
    )


def write_product_modelfile(*, adapter_path: Path, modelfile_out: Path) -> Path:
    """Write an explicit non-product note. Modelfile alone is never sonec."""
    from sonec.training.weights import weight_status

    status = weight_status(adapter_path)
    try:
        rel = adapter_path.resolve().relative_to(Path.cwd().resolve())
        adapter_display = str(rel)
    except ValueError:
        adapter_display = str(adapter_path)
    body = f"""# Ollama chat tag (optional runner). Product weights: {adapter_display}
# Ready: {status.ready} — {status.detail}
# Serve specialized weights: sonec serve-llm
# Rebuild: ollama create sonec -f Modelfile
# Chat: ollama run sonec --think=false

FROM {BASE_MODEL}

PARAMETER temperature 0.2
PARAMETER top_p 0.9
PARAMETER num_ctx 32768

SYSTEM \"\"\"{PRODUCT_SYSTEM}
\"\"\"
"""
    modelfile_out.write_text(body, encoding="utf-8")
    return modelfile_out


def run_train_step(
    *,
    root: Path,
    sft_iters: int = 300,
    gold_n: int = 24,
    train_n: int = 40,
    rollout_group: int = 8,
    rl_group: int = 4,
    rl_limit: int = 16,
    skip_rl: bool = False,
    skip_sft: bool = False,
    rft_after_rl: bool = False,
    skip_fuel: bool = False,
    live_fuel: bool = True,
    live_rl: bool = True,
    mlx_model: str | None = None,
    reset: bool = False,
    corpus_dir: Path | None = None,
    model: str | None = None,
    backend: str = "auto",
    hf_model: str | None = None,
    task_suite: Path | None = None,
    snapshot_root: Path | None = None,
) -> list[TrainReport]:
    """One specialization step on live passing trajectories (not mock chat)."""
    from sonec.training.backends import detect_backend, run_sft
    from sonec.training.weights import weight_status, write_product_manifest

    reports: list[TrainReport] = []
    art = root / "artifacts" / "train"
    if reset and art.exists():
        shutil.rmtree(art)
    art.mkdir(parents=True, exist_ok=True)

    info = detect_backend(backend)  # type: ignore[arg-type]
    reports.append(
        TrainReport(
            "backend",
            info.available or skip_sft,
            f"{info.name}: {info.detail}",
            {"adapter_dir": str(info.adapter_dir)},
        )
    )
    adapter = info.adapter_dir
    mlx_base = resolve_mlx_base(mlx_model)
    from sonec.training.backends import CPU_BASE_HF

    if info.name == "cpu":
        # Product 2B HF is too large for zero-GPU hosts; use small default unless
        # the caller explicitly passed a non-default --hf-model.
        hf_base = (
            CPU_BASE_HF if hf_model is None or hf_model == BASE_HF else hf_model
        )
    else:
        hf_base = hf_model or BASE_HF
    if info.name == "mlx":
        inference_model = model or mlx_base
        sft_model = mlx_base
    else:
        inference_model = model or hf_base
        sft_model = hf_base

    external_data_provenance: dict[str, Any] | None = None
    if corpus_dir is not None:
        corpus_path = corpus_dir.expanduser().resolve()
        try:
            external_data_provenance = _external_corpus_provenance(corpus_path)
        except Exception as exc:  # noqa: BLE001
            reports.append(TrainReport("corpus", False, str(exc), {"corpus": str(corpus_path)}))
            return reports
        paths = {
            "mlx_dir": corpus_path if (corpus_path / "train.jsonl").exists() else corpus_path / "mlx_data",
            "mlx_train": (
                corpus_path / "train.jsonl"
                if (corpus_path / "train.jsonl").exists()
                else corpus_path / "mlx_data" / "train.jsonl"
            ),
        }
        reports.append(
            TrainReport("corpus", True, f"reused {paths['mlx_dir']}", {k: str(v) for k, v in paths.items()})
        )
    else:
        if not skip_fuel:
            fuel_dir = art / "fuel"
            try:
                rollouts = prepare_rollout_fuel(
                    fuel_dir,
                    group_size=rollout_group,
                    train_n=train_n,
                    live=live_fuel,
                    model=inference_model if live_fuel else None,
                    task_suite=task_suite,
                    snapshot_root=snapshot_root,
                )
                reports.append(
                    TrainReport(
                        "fuel",
                        True,
                        f"live={live_fuel} rollouts={rollouts}",
                        {"rollouts": str(rollouts)},
                    )
                )
            except Exception as exc:  # noqa: BLE001
                reports.append(TrainReport("fuel", False, str(exc), {}))
                return reports
        else:
            rollouts = art / "fuel" / "rollouts.jsonl"
            if not rollouts.exists():
                reports.append(TrainReport("fuel", False, f"missing {rollouts}", {}))
                return reports
            reports.append(TrainReport("fuel", True, f"reused {rollouts}", {"rollouts": str(rollouts)}))

        try:
            corpus_out = art / "sft_corpus"
            paths = assemble_sft_corpus(rollouts_jsonl=rollouts, out_dir=corpus_out, gold_n=gold_n)
            reports.append(
                TrainReport(
                    "corpus",
                    True,
                    f"examples in {paths['mlx_dir']}",
                    {k: str(v) for k, v in paths.items()},
                )
            )
        except Exception as exc:  # noqa: BLE001
            reports.append(TrainReport("corpus", False, str(exc), {}))
            return reports

    if not skip_sft:
        if not info.available:
            reports.append(
                TrainReport(
                    "sft",
                    False,
                    info.detail,
                    {"hint": "Install train extras for your platform, then re-run."},
                )
            )
        else:
            sft = run_sft(
                backend=info.name,  # type: ignore[arg-type]
                data_dir=Path(paths["mlx_dir"]),
                adapter_path=adapter,
                model=sft_model,
                iters=sft_iters,
                root=root,
            )
            status = weight_status(adapter)
            reports.append(
                TrainReport(
                    "sft",
                    sft.ok and status.ready,
                    (
                        sft.detail
                        if sft.ok and status.ready
                        else f"{sft.detail}; NO WEIGHTS: {status.detail}"
                    ),
                    sft.paths,
                )
            )
    else:
        reports.append(TrainReport("sft", True, "skipped", {}))

    if skip_rl:
        reports.append(TrainReport("rl_rejection", True, "skipped by request", {}))
    else:
        reports.append(
            run_rl_rejection_round(
                out_dir=art / "rl",
                group_size=rl_group,
                limit=rl_limit,
                live=live_rl,
                model=inference_model,
                task_suite=task_suite,
                snapshot_root=snapshot_root,
            )
        )

    fuel_rollouts = art / "fuel" / "rollouts.jsonl"
    rl_rollouts = art / "rl" / "rollouts" / "rollouts.jsonl"
    winners_path = art / "rl" / "winners.jsonl"
    if (
        (not skip_sft or rft_after_rl)
        and not skip_rl
        and info.available
        and winners_path.is_file()
        and winners_path.stat().st_size > 0
        and (corpus_dir is not None or fuel_rollouts.is_file())
    ):
        combined = art / "sft_corpus_rft" / "combined_rollouts.jsonl"
        sources = [
            path
            for path in (fuel_rollouts if corpus_dir is None else None, rl_rollouts)
            if path is not None and path.is_file()
        ]
        n_lines = _concat_jsonl(sources, combined)
        if n_lines > 0:
            try:
                rft_paths = assemble_sft_corpus(
                    rollouts_jsonl=combined,
                    out_dir=art / "sft_corpus_rft",
                    gold_n=0 if corpus_dir is not None else max(gold_n, 64),
                )
                rft_iters = max(80, sft_iters // 3)
                if info.name == "cpu":
                    # Keep zero-GPU RFT short — proof of pipeline, not product scale.
                    rft_iters = max(10, min(40, sft_iters))
                rft_data_dir = Path(rft_paths["mlx_dir"])
                if corpus_dir is not None:
                    external_train = Path(paths["mlx_train"])
                    external_valid = external_train.with_name("valid.jsonl")
                    rft_train = Path(rft_paths["mlx_train"])
                    rft_valid = rft_data_dir / "valid.jsonl"
                    combined_data_dir = art / "sft_corpus_rft" / "combined_mlx_data"
                    _concat_jsonl(
                        [external_train, rft_train], combined_data_dir / "train.jsonl"
                    )
                    valid_sources = [
                        path
                        for path in (external_valid, rft_valid)
                        if path.is_file() and path.stat().st_size > 0
                    ]
                    _concat_jsonl(valid_sources, combined_data_dir / "valid.jsonl")
                    rft_data_dir = combined_data_dir
                rft = run_sft(
                    backend=info.name,  # type: ignore[arg-type]
                    data_dir=rft_data_dir,
                    adapter_path=adapter,
                    model=sft_model,
                    iters=rft_iters,
                    root=root,
                )
                reports.append(
                    TrainReport(
                        phase="rft_sft",
                        ok=rft.ok,
                        detail=(
                            f"{rft.detail}; rollout_lines={n_lines}; "
                            f"external_corpus_included={corpus_dir is not None}"
                        ),
                        paths={
                            **rft.paths,
                            "combined_rollouts": str(combined),
                            "data_dir": str(rft_data_dir),
                        },
                    )
                )
            except Exception as exc:  # noqa: BLE001
                reports.append(TrainReport("rft_sft", False, str(exc), {}))

    manifest = write_product_manifest(
        adapter_dir=adapter,
        mlx_base=mlx_base,
        root=root,
        backend=info.name,
        base_hf=hf_base,
    )
    status = weight_status(adapter)
    reports.append(
        TrainReport(
            "product",
            status.ready,
            status.detail if status.ready else f"not ready — {status.detail}",
            {"manifest": str(manifest), "adapter": str(adapter)},
        )
    )

    mf = write_product_modelfile(adapter_path=adapter, modelfile_out=root / "Modelfile")
    reports.append(TrainReport("modelfile", True, f"updated {mf}", {"modelfile": str(mf)}))

    snapshots_used: bool | None = None if corpus_dir else False
    snapshot_revision_data: list[dict[str, Any]] | None = None
    if task_suite:
        from sonec.eval.harness import EvalHarness

        report_tasks = EvalHarness.load_tasks(task_suite)
        snapshots_used = any(task.seed_snapshot for task in report_tasks)
        snapshot_revision_data = _snapshot_provenance(report_tasks, snapshot_root)
    if skip_rl:
        rl_source = "skipped"
    elif task_suite:
        rl_source = (
            "live_model_rejection_rollouts_on_repository_task_suite"
            if live_rl
            else "mock_oracle_rejection_rollouts_on_repository_task_suite"
        )
    else:
        rl_source = (
            "live_model_rejection_rollouts_on_synthetic_trainbench"
            if live_rl
            else "mock_oracle_rejection_rollouts_on_synthetic_trainbench"
        )

    _write_json(
        art / "TRAIN_REPORT.json",
        {
            "product": PRODUCT_MODEL,
            "author": "Suryanshu Nabheet",
            "base": BASE_MODEL,
            "base_hf": BASE_HF,
            "mlx_base": mlx_base,
            "backend": info.name,
            "live_fuel": live_fuel,
            "live_rl": live_rl,
            "training_data": {
                "fuel": "reused_external_corpus"
                if corpus_dir
                else (
                    "live_model_rollouts_on_synthetic_trainbench"
                    if live_fuel
                    else "mock_oracle_rollouts_on_synthetic_trainbench"
                ),
                "rl": rl_source,
                "repository_snapshots_used": snapshots_used,
                "repository_snapshots": snapshot_revision_data,
                "task_suite": str(task_suite.resolve()) if task_suite else None,
                "task_suite_sha256": (
                    hashlib.sha256(task_suite.read_bytes()).hexdigest() if task_suite else None
                ),
                "external_corpus_provenance": external_data_provenance,
                "gold_examples_included": gold_n > 0 and corpus_dir is None,
                "reused_corpus": str(corpus_dir.resolve()) if corpus_dir else None,
            },
            "weights_ready": status.ready,
            "phases": [r.__dict__ for r in reports],
        },
    )
    return reports


# Back-compat alias removed — use run_train_step.
