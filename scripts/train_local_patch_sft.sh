#!/usr/bin/env bash
# Build and train the real open-source patch SFT corpus on Apple Silicon MLX.
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
SONEC_BIN="${SONEC_BIN:-$ROOT/.venv/bin/sonec}"
PYTHON_BIN="${PYTHON_BIN:-$ROOT/.venv/bin/python}"
HISTORY_DEPTH="${HISTORY_DEPTH:-500}"
SFT_ITERS="${SFT_ITERS:-500}"
RUN_CAPABILITYBENCH="${RUN_CAPABILITYBENCH:-1}"
BENCH_REPEATS="${BENCH_REPEATS:-3}"

if [[ "$(uname -s)" != "Darwin" || "$(uname -m)" != "arm64" ]]; then
  echo "This script targets Apple Silicon with MLX. Use a supported local CUDA setup on Linux." >&2
  exit 2
fi
if [[ ! -x "$SONEC_BIN" || ! -x "$PYTHON_BIN" ]]; then
  echo "Missing project environment. Create .venv and install sonec plus its MLX training extra." >&2
  exit 2
fi
if ! "$PYTHON_BIN" -c 'import mlx_lm' >/dev/null 2>&1; then
  echo "MLX training is unavailable. Install the project MLX training extra, then retry." >&2
  exit 2
fi

echo "=== Sync pinned, license-checked repositories ==="
"$SONEC_BIN" corpora --sync --only vscode-extension-samples,openai-codex
"$PYTHON_BIN" - <<'PY'
import json
from pathlib import Path

rows = json.loads(Path("corpora/sync_status.json").read_text(encoding="utf-8"))
expected = {"vscode-extension-samples", "openai-codex"}
seen = set()
for row in rows:
    if row.get("id") not in expected:
        continue
    seen.add(row["id"])
    if (
        row.get("status") not in {"cloned", "updated"}
        or row.get("license_verified") is not True
        or row.get("working_tree_clean") is not True
    ):
        raise SystemExit(f"Corpus/license gate failed: {row}")
if seen != expected:
    raise SystemExit(f"Missing corpus sync results: {sorted(expected - seen)}")
PY

echo "=== Fetch bounded history from pinned commits ==="
git -C corpora/vscode-extension-samples fetch --depth "$HISTORY_DEPTH" origin \
  ea85cf9019d7d777b666445e6988a712096e0cd9
git -C corpora/openai-codex fetch --depth "$HISTORY_DEPTH" origin \
  8eb11e410dab255ba2cb9ab4545b73e4805a3e1a

echo "=== Mine source patch SFT and combine ==="
"$SONEC_BIN" mine-history \
  --repo corpora/vscode-extension-samples --license-spdx MIT \
  --limit "$HISTORY_DEPTH" --out artifacts/train/vscode_patch_sft
"$SONEC_BIN" mine-history \
  --repo corpora/openai-codex --license-spdx Apache-2.0 \
  --limit "$HISTORY_DEPTH" --out artifacts/train/openai_codex_patch_sft
"$SONEC_BIN" combine-patch-sft \
  --input artifacts/train/vscode_patch_sft \
  --input artifacts/train/openai_codex_patch_sft \
  --out artifacts/train/open_source_patch_sft

echo "=== Train patch SFT only ==="
"$SONEC_BIN" train --step \
  --backend mlx \
  --sft-iters "$SFT_ITERS" \
  --corpus artifacts/train/open_source_patch_sft \
  --gold-n 0 --skip-rl

if [[ "$RUN_CAPABILITYBENCH" == "1" ]]; then
  echo "=== Matched base-versus-adapter CapabilityBench (200 tasks, $BENCH_REPEATS repeats) ==="
  REPEATS="$BENCH_REPEATS" SKIP_SFT=1 SKIP_BOARD=1 ./scripts/capabilitybench_e2e.sh
elif [[ "$RUN_CAPABILITYBENCH" != "0" ]]; then
  echo "RUN_CAPABILITYBENCH must be 0 or 1 (got: $RUN_CAPABILITYBENCH)" >&2
  exit 2
else
  echo "Benchmark skipped by RUN_CAPABILITYBENCH=0."
fi

echo "Training pipeline finished. Review docs/results/COMPARE_REPORT.md before judging model quality."
