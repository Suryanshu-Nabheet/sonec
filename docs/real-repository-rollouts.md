# Real repository rollout tasks

`sonec corpora --sync` checks out repository snapshots. A graded task suite can
now use those snapshots as rollout workspaces instead of copying miniature
`seed_files` into an empty directory.

The configured VS Code extension samples source is pinned to commit
`ea85cf9019d7d777b666445e6988a712096e0cd9`. Its top-level `LICENSE` was
checked as MIT; `corpora --sync` records the resolved commit, origin, clean
state, and license check in `corpora/sync_status.json`.

## Patch SFT from repository history

For repos with useful commit messages, `mine-history` exports bounded source
diffs as patch-only SFT. It requires a clean repository and an explicit license
whose top-level license text matches a supported marker. It excludes merges,
generated/vendor paths, oversized patches, and non-source-only commits. A
shallow checkout must first fetch history:

```bash
git -C corpora/vscode-extension-samples fetch --unshallow origin main
sonec mine-history \
  --repo corpora/vscode-extension-samples \
  --license-spdx MIT \
  --limit 2000 \
  --out artifacts/train/vscode_patch_sft
sonec mine-history \
  --repo corpora/openai-codex \
  --license-spdx Apache-2.0 \
  --limit 500 \
  --out artifacts/train/openai_codex_patch_sft
sonec combine-patch-sft \
  --input artifacts/train/vscode_patch_sft \
  --input artifacts/train/openai_codex_patch_sft \
  --out artifacts/train/open_source_patch_sft
```

Each mined corpus is marked `git_commit_patch_sft`, `graded=false`, and
`tool_trajectory=false`; the combined summary records the same patch-only
provenance and preserves each license. These examples can contribute edit-pattern
SFT; they are not a replacement for repository tasks with deterministic graders
or model-generated rollouts for RL. To train only on the combined patch corpus,
pass it through `--corpus` and use `--skip-rl` so unrelated TrainBench rejection
rollouts are not added:

```bash
sonec train --step \
  --corpus artifacts/train/open_source_patch_sft \
  --gold-n 0 --skip-rl \
  --backend mlx
```

After patch SFT, start the trained adapter in one terminal:

```bash
sonec serve-llm
```

Then collect graded live repository rollouts and train the winners in a second
terminal. The configured local model endpoint in `.env` must point at that
server:

```bash
sonec train --step \
  --backend mlx \
  --corpus artifacts/train/open_source_patch_sft \
  --task-suite examples/training/repository_tasks_v1.json \
  --snapshot-root corpora \
  --gold-n 0 --skip-sft --rft-after-rl \
  --live-rl --rl-group 4 --rl-limit 1
```

Passing rejection winners are converted to tool-call SFT and trained in a
second pass together with the original patch corpus. `TRAIN_REPORT.json` records
that repository task suite as the RL source. The checked-in suite is a
single-task bootstrap on the pinned FastAPI snapshot; expand it with more
independently graded tasks before treating it as a broad coding curriculum.

When a corpus is reused, `TRAIN_REPORT.json` records its train/validation
SHA-256 values and embedded license manifest, tying the adapter report to the
exact data files used for the run.

For a one-command Apple Silicon setup and patch-SFT run, create the project
environment once, then run the checked script:

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -e '.[train]'
./scripts/train_local_patch_sft.sh
```

`HISTORY_DEPTH` and `SFT_ITERS` can be set before running the script. It
syncs and verifies five pinned sources (VS Code extension samples, OpenAI Codex,
FastAPI, Pydantic, and Ruff), fetches bounded history, builds the 90/10 SFT
corpus, and runs MLX SFT without starting RL. Their pinned top-level licenses
were checked as MIT except OpenAI Codex (Apache-2.0). By default,
it then runs the 200-task matched MLX base-versus-adapter CapabilityBench and
writes `docs/results/COMPARE_REPORT.md`; by default it repeats each task three
times per arm, so expect that evaluation to take a long time. Set
`BENCH_REPEATS=1` for a quicker check, or `RUN_CAPABILITYBENCH=0` to stop after
SFT during iteration. This is a patch-edit specialization run; benchmark
results determine whether it improved Sonec. It does not guarantee a top
competition score.

At `HISTORY_DEPTH=500`, the current pinned source run yielded 1,386 patch
examples (1,238 train / 148 validation):

| Source | License | Pinned commit | Examples |
| --- | --- | --- | ---: |
| VS Code extension samples | MIT | `ea85cf9019d7d777b666445e6988a712096e0cd9` | 257 |
| OpenAI Codex | Apache-2.0 | `8eb11e410dab255ba2cb9ab4545b73e4805a3e1` | 371 |
| FastAPI | MIT | `daed8bb9bb6b89cfff877aa7014fe82d6352add1` | 138 |
| Pydantic | MIT | `9b7d695f1a77d838387f71b3051546bc5a7b918e` | 286 |
| Ruff | MIT | `a9021780829f902e04e3ab0f1991c66e1f09c220` | 334 |

These are patch-only examples mined from commit diffs, not graded agent
trajectories. The run report keeps that distinction and the corpus provenance.

Each task can set `seed_snapshot` to a path relative to `--snapshot-root`:

```json
{
  "tasks": [
    {
      "id": "sample-fix-001",
      "name": "Fix the sample parser edge case",
      "prompt": "Fix the parser so an empty optional value is preserved. Add or update a regression test and run the focused test.",
      "difficulty": "medium",
      "tags": ["bugfix", "tests"],
      "seed_snapshot": "my-repository",
      "checks": [
        {"kind": "command", "path": "python -m pytest -q tests/test_parser.py"}
      ]
    }
  ]
}
```

Run live rollouts and rejection sampling against the same task suite with:

```bash
sonec train --step \
  --task-suite examples/my_repo_tasks.json \
  --snapshot-root corpora \
  --live-fuel --live-rl \
  --gold-n 0
```

Use pinned, clean repository revisions for reproducible data. The snapshot
reference is restricted to the selected snapshot root; `.git` metadata is
omitted from each disposable workspace and symlinks are rejected. Task checks
must provide deterministic grading, usually through focused tests. A repository
clone by itself is not a training example, and this path does not create issue
prompts or graders automatically. The report records the task-suite path and
SHA-256, plus each referenced repository's Git commit, origin, and working-tree
cleanliness when available, so results can be tied back to source snapshots.
