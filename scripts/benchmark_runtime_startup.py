#!/usr/bin/env python3
"""Measure Sonec runtime construction and repository-index startup costs."""

from __future__ import annotations

import argparse
import json
import platform
import statistics
import tempfile
import time
from pathlib import Path

from sonec.app import build_runtime
from sonec.core.config import load_settings
from sonec.core.workspace import Workspace
from sonec.harness.versioning import HARNESS_VERSION
from sonec.indexing.index import RepositoryIndex
from sonec.llm.provider import MockProvider


def _measure_ms(action, repeats: int) -> list[float]:
    samples: list[float] = []
    for _ in range(repeats):
        started = time.perf_counter()
        action()
        samples.append((time.perf_counter() - started) * 1000)
    return samples


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workspace", type=Path, default=Path.cwd())
    parser.add_argument("--repeats", type=int, default=5)
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("--repeats must be at least 1")

    root = args.workspace.expanduser().resolve()
    settings = load_settings(workspace=root, provider="mock")
    with tempfile.TemporaryDirectory(prefix="sonec-startup-bench-") as temp_dir:
        log_dir = Path(temp_dir) / "logs"

        def make_runtime() -> None:
            build_runtime(
                settings=settings,
                provider=MockProvider(),
                persist_memory=False,
                log_dir=log_dir,
            )

        def build_index() -> int:
            return RepositoryIndex(
                Workspace(root), max_file_bytes=settings.index_max_file_bytes
            ).build()

        runtime_samples = _measure_ms(make_runtime, args.repeats)
        index_samples = _measure_ms(build_index, args.repeats)

    payload = {
        "harness_version": HARNESS_VERSION,
        "workspace": str(root),
        "platform": platform.platform(),
        "python": platform.python_version(),
        "repeats": args.repeats,
        "indexed_files": build_index(),
        "runtime_setup_ms": runtime_samples,
        "runtime_setup_median_ms": statistics.median(runtime_samples),
        "index_build_ms": index_samples,
        "index_build_median_ms": statistics.median(index_samples),
        "estimated_eager_startup_median_ms": (
            statistics.median(runtime_samples) + statistics.median(index_samples)
        ),
        "note": "Eager startup is estimated as current runtime setup plus standalone index build median.",
    }
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
