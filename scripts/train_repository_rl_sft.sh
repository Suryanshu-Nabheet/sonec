#!/usr/bin/env bash
# Continue patch SFT with live, graded repository rollouts on Apple Silicon.
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
SONEC_BIN="${SONEC_BIN:-$ROOT/.venv/bin/sonec}"
PYTHON_BIN="${PYTHON_BIN:-$ROOT/.venv/bin/python}"
RL_PORT="${RL_PORT:-8082}"
RL_GROUP="${RL_GROUP:-4}"
RL_LIMIT="${RL_LIMIT:-1}"
RL_TASK_SUITE="${RL_TASK_SUITE:-examples/training/repository_tasks_v1.json}"
RL_SNAPSHOT_ROOT="${RL_SNAPSHOT_ROOT:-corpora}"
RUN_CAPABILITYBENCH="${RUN_CAPABILITYBENCH:-1}"
BENCH_REPEATS="${BENCH_REPEATS:-3}"
RL_LOG="artifacts/logs/repository_rl_$(date +%Y%m%d_%H%M%S).log"
RL_PID=""

if [[ "$(uname -s)" != "Darwin" || "$(uname -m)" != "arm64" ]]; then
  echo "This script targets Apple Silicon with MLX." >&2
  exit 2
fi
if [[ ! -x "$SONEC_BIN" || ! -x "$PYTHON_BIN" ]]; then
  echo "Missing project environment. Create .venv and install sonec[train]." >&2
  exit 2
fi
if ! "$PYTHON_BIN" -c 'import mlx_lm' >/dev/null 2>&1; then
  echo "MLX training is unavailable. Install sonec[train], then retry." >&2
  exit 2
fi
if ! command -v curl >/dev/null 2>&1; then
  echo "curl is required to check local model readiness." >&2
  exit 2
fi
if [[ ! -f "$RL_TASK_SUITE" || ! -d "$RL_SNAPSHOT_ROOT" ]]; then
  echo "Missing task suite or snapshot root: $RL_TASK_SUITE / $RL_SNAPSHOT_ROOT" >&2
  exit 2
fi
if [[ ! "$RL_GROUP" =~ ^[1-9][0-9]*$ || ! "$RL_LIMIT" =~ ^[1-9][0-9]*$ ]]; then
  echo "RL_GROUP and RL_LIMIT must be positive integers." >&2
  exit 2
fi
if [[ "$RUN_CAPABILITYBENCH" != "0" && "$RUN_CAPABILITYBENCH" != "1" ]]; then
  echo "RUN_CAPABILITYBENCH must be 0 or 1." >&2
  exit 2
fi
if [[ ! "$BENCH_REPEATS" =~ ^[1-9][0-9]*$ ]]; then
  echo "BENCH_REPEATS must be a positive integer." >&2
  exit 2
fi
mkdir -p artifacts/logs

cleanup() {
  if [[ -n "$RL_PID" ]]; then
    children="$(pgrep -P "$RL_PID" 2>/dev/null || true)"
    if [[ -n "$children" ]]; then
      kill $children 2>/dev/null || true
    fi
    kill "$RL_PID" 2>/dev/null || true
    wait "$RL_PID" 2>/dev/null || true
  fi
}
trap cleanup EXIT
trap 'cleanup; exit 130' INT TERM

"$SONEC_BIN" weights
"$PYTHON_BIN" - <<'PY'
from pathlib import Path
from sonec.training.weights import weight_status

status = weight_status(Path("artifacts/train/checkpoints/sonec-sft-mlx"))
if not status.ready or status.backend != "mlx":
    raise SystemExit(f"Expected a ready MLX patch-SFT adapter: {status.detail}")
PY
RL_URL="http://127.0.0.1:$RL_PORT/v1"
RL_MODEL="mlx-community/Qwen3.5-2B-4bit"
echo "=== Serve current Sonec adapter for live rollouts at $RL_URL ==="
"$SONEC_BIN" serve-llm --backend mlx --host 127.0.0.1 --port "$RL_PORT" \
  --model "$RL_MODEL" >"$RL_LOG" 2>&1 &
RL_PID=$!

ready=0
for _ in $(seq 1 90); do
  if curl -fsS "$RL_URL/models" | RL_MODEL="$RL_MODEL" "$PYTHON_BIN" -c '
import json, os, sys
models = json.load(sys.stdin).get("data", [])
if not any(model.get("id") == os.environ["RL_MODEL"] for model in models):
    raise SystemExit(1)
'; then
    if ! kill -0 "$RL_PID" 2>/dev/null; then
      echo "Model port is responding but the launched server exited; check port $RL_PORT." >&2
      exit 1
    fi
    ready=1
    break
  fi
  if ! kill -0 "$RL_PID" 2>/dev/null; then
    echo "Model server exited before becoming ready; see $RL_LOG" >&2
    exit 1
  fi
  sleep 2
done
if [[ "$ready" != "1" ]]; then
  echo "Model server did not become ready; see $RL_LOG" >&2
  exit 1
fi

echo "=== Live repository rejection sampling and RFT SFT ==="
SONEC_BASE_URL="$RL_URL" SONEC_MODEL="$RL_MODEL" "$SONEC_BIN" train --step \
  --backend mlx \
  --corpus artifacts/train/open_source_patch_sft \
  --task-suite "$RL_TASK_SUITE" \
  --snapshot-root "$RL_SNAPSHOT_ROOT" \
  --gold-n 0 --skip-sft --rft-after-rl \
  --live-rl --rl-group "$RL_GROUP" --rl-limit "$RL_LIMIT"

"$PYTHON_BIN" - <<'PY'
import json
from pathlib import Path

report = json.loads(Path("artifacts/train/TRAIN_REPORT.json").read_text(encoding="utf-8"))
stats = json.loads(Path("artifacts/train/rl/rl_stats.json").read_text(encoding="utf-8"))
rft = next((phase for phase in report["phases"] if phase["phase"] == "rft_sft"), None)
if stats.get("live") is not True or stats.get("winners", 0) < 1:
    raise SystemExit(f"No live passing repository rollout was produced: {stats}")
if not rft or rft.get("ok") is not True:
    raise SystemExit(f"RFT SFT did not produce a ready training phase: {rft}")
print(f"live_winners={stats['winners']} rft={rft['detail']}")
PY

cleanup
RL_PID=""
if [[ "$RUN_CAPABILITYBENCH" == "1" ]]; then
  echo "=== Matched repeated CapabilityBench ==="
  REPEATS="$BENCH_REPEATS" SKIP_SFT=1 SKIP_BOARD=1 ./scripts/capabilitybench_e2e.sh
elif [[ "$RUN_CAPABILITYBENCH" != "0" ]]; then
  echo "RUN_CAPABILITYBENCH must be 0 or 1 (got: $RUN_CAPABILITYBENCH)" >&2
  exit 2
fi

echo "Repository RL pipeline finished. Review artifacts/train/TRAIN_REPORT.json and docs/results/COMPARE_REPORT.md."
