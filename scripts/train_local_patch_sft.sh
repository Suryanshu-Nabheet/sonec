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
ADAPTER="artifacts/train/checkpoints/sonec-sft-mlx"
BACKUP="artifacts/train/previous_sonec_sft_mlx"
BASELINE_DIR="artifacts/benchmarks/pre_patch_sft"
PROMOTION_PENDING=0

restore_adapter() {
  if [[ "$PROMOTION_PENDING" == "1" ]]; then
    rm -rf "$ADAPTER"
    if [[ -d "$BACKUP" ]]; then
      mv "$BACKUP" "$ADAPTER"
    fi
  fi
}
trap restore_adapter EXIT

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

if [[ "$RUN_CAPABILITYBENCH" == "1" ]]; then
  if [[ ! "$BENCH_REPEATS" =~ ^[1-9][0-9]*$ ]]; then
    echo "BENCH_REPEATS must be a positive integer (got: $BENCH_REPEATS)" >&2
    exit 2
  fi
  READY_ADAPTER="$($PYTHON_BIN -c 'from pathlib import Path; from sonec.training.weights import weight_status; print("yes" if weight_status(Path("artifacts/train/checkpoints/sonec-sft-mlx")).ready else "no")')"
  if [[ "$READY_ADAPTER" == "yes" ]]; then
    echo "=== Matched pre-training adapter baseline ==="
    rm -rf "$BASELINE_DIR"
    REPEATS="$BENCH_REPEATS" SKIP_SFT=1 SKIP_BOARD=1 COMPARE_OUT="$BASELINE_DIR" \
      ./scripts/capabilitybench_e2e.sh
    rm -rf "$BACKUP"
    cp -a "$ADAPTER" "$BACKUP"
    PROMOTION_PENDING=1
  fi
fi

echo "=== Sync pinned, license-checked repositories ==="
"$SONEC_BIN" corpora --sync --only vscode-extension-samples,openai-codex,fastapi,pydantic,ruff
"$PYTHON_BIN" - <<'PY'
import json
from pathlib import Path

rows = json.loads(Path("corpora/sync_status.json").read_text(encoding="utf-8"))
expected = {
    "vscode-extension-samples",
    "openai-codex",
    "fastapi",
    "pydantic",
    "ruff",
}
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
CORPORA=(vscode-extension-samples openai-codex fastapi pydantic ruff)
REFS=(ea85cf9019d7d777b666445e6988a712096e0cd9 8eb11e410dab255ba2cb9ab4545b73e4805a3e1a \
  daed8bb9bb6b89cfff877aa7014fe82d6352add1 9b7d695f1a77d838387f71b3051546bc5a7b918e \
  a9021780829f902e04e3ab0f1991c66e1f09c220)
LICENSES=(MIT Apache-2.0 MIT MIT MIT)
for index in "${!CORPORA[@]}"; do
  repo="${CORPORA[$index]}"
  git -C "corpora/$repo" fetch --depth "$HISTORY_DEPTH" origin "${REFS[$index]}"
done

echo "=== Mine source patch SFT and combine ==="
COMBINE_ARGS=()
for index in "${!CORPORA[@]}"; do
  repo="${CORPORA[$index]}"
  corpus_dir="artifacts/train/${repo}_patch_sft"
  "$SONEC_BIN" mine-history \
    --repo "corpora/$repo" --license-spdx "${LICENSES[$index]}" \
    --limit "$HISTORY_DEPTH" --out "$corpus_dir"
  COMBINE_ARGS+=(--input "$corpus_dir")
done
"$SONEC_BIN" combine-patch-sft "${COMBINE_ARGS[@]}" \
  --out artifacts/train/open_source_patch_sft

echo "=== Train patch SFT only ==="
if [[ "$RUN_CAPABILITYBENCH" == "1" ]]; then
  PROMOTION_PENDING=1
fi
"$SONEC_BIN" train --step \
  --backend mlx \
  --sft-iters "$SFT_ITERS" \
  --corpus artifacts/train/open_source_patch_sft \
  --gold-n 0 --skip-rl

if [[ "$RUN_CAPABILITYBENCH" == "1" ]]; then
  echo "=== Matched base-versus-adapter CapabilityBench (200 tasks, $BENCH_REPEATS repeats) ==="
  REPEATS="$BENCH_REPEATS" SKIP_SFT=1 SKIP_BOARD=1 ./scripts/capabilitybench_e2e.sh
  echo "=== Evaluate adapter promotion gate ==="
  "$PYTHON_BIN" - "$BASELINE_DIR/COMPARE_REPORT.json" <<'PY'
import sys
from pathlib import Path
from sonec.training.promotion import decide_promotion, write_promotion_report

baseline = Path(sys.argv[1])
baseline = baseline if baseline.is_file() else None
result = decide_promotion(Path("docs/results/COMPARE_REPORT.json"), baseline)
write_promotion_report(result, Path("artifacts/train/PROMOTION_REPORT.json"))
print(result)
if not result["promote"]:
    raise SystemExit(3)
PY
  if [[ "$PROMOTION_PENDING" == "1" ]]; then
    rm -rf "$BACKUP"
    PROMOTION_PENDING=0
  fi
elif [[ "$RUN_CAPABILITYBENCH" != "0" ]]; then
  echo "RUN_CAPABILITYBENCH must be 0 or 1 (got: $RUN_CAPABILITYBENCH)" >&2
  exit 2
else
  echo "Benchmark skipped by RUN_CAPABILITYBENCH=0."
fi

echo "Training pipeline finished. Review docs/results/COMPARE_REPORT.md and artifacts/train/PROMOTION_REPORT.json before judging model quality."
