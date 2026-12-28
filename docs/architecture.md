# sonec architecture

**sonec** is a coding model plus the training/serving stack: thin identity, tools, frozen harness, graded evidence. Base weights are Apache-2.0 (NOTICE); the product name is the specialized LoRA adapter `sonec`.

```
CLI / MCP / HTTP
  → thin identity + tools
  → AgentRuntime (frozen)
    → evidence graders (files, parses, only_files restraint, …)
  → TrainBench → SFT (MLX / Unsloth / Axolotl / CPU) → RFT → product LoRA
  → compare / leaderboard
      smoke: ab_agent_2b_hard (minutes)
      decision: CapabilityBench 200 (hours)
```

| Layer | Entry |
| --- | --- |
| Specialize | `./scripts/overnight_specialize.sh` or `sonec train --step --backend auto` |
| Linux CUDA | `sonec train --step --backend unsloth` (or `axolotl`) |
| Zero-GPU | `sonec train --step --backend cpu --mock-fuel` (pipeline proof) |
| Smoke board | `SUITE=…/ab_agent_2b_hard.json SKIP_GRPO=1 ./scripts/world_rl_leaderboard.sh` |
| Cap200 board | `SKIP_SFT=1 ./scripts/capabilitybench_e2e.sh` |
| Decision metric | CapabilityBench 200 (sealed; never training fuel) |
| Training fuel | TrainBench + verified live trajectories |
| Inference | `sonec serve-llm` → OpenAI-compatible `/v1` (MLX or PEFT) |

## Harness details that matter

- Harness schema v1.5 exposes `fs_patch` for multiple exact, unique SEARCH/REPLACE edits that validate before writing, plus relevant project-memory recall at run start and explicit `memory_note` / `memory_search` tools. Repository indexing is on demand, not a startup prerequisite.
- The prompt favors localized patch tools on existing files and tells the agent to inspect and recover from a failed verification command instead of repeating it unchanged.
- The runtime blocks an immediate identical retry after a tool failure and returns a recovery instruction; changed arguments or a successful intervening tool call are still allowed.
- Training defaults include 24 curated bootstrap examples covering the new patch, memory, and recovery behaviors. This is format supervision, not proof of a capability gain.
- SFT and GRPO-lite train/validation assignment is stable by normalized task key, keeping repeated rollouts and duplicate prompts on one side; validation examples are exported separately.
- MLX, Unsloth, Axolotl, and CPU PEFT consume the held-out split for validation; PEFT target modules are selected from the model's actual projection names so hybrid Gated DeltaNet layers can be included when present.
- Runtime startup avoids eager repository indexing; see [the startup benchmark](results/STARTUP_BENCHMARK.md) for the local measurement and reproducible command.
- Live compare and leaderboard support independent `--repeats` per task and record unique task count, replicate count, tool usage, tool errors, harness version, and benchmark suite SHA256. Leaderboard cache reuse requires the same suite hash and repeat count.
- **Write-first / patch-after-read** in the system prompt — agents must not stop after `fs_read` alone.
- **Small-file `fs_read`** returns raw text (no `N|` prefixes) so edits paste correctly.
- **`only_files` checks** — restraint tasks fail if unexpected files appear; harness noise (`.trajectories`, `.sonec`) is ignored.
- **Executable verify** — Cap200 verify tasks use `python_exec` / `command` (exit 0) via TerminalService.
- **Sealed exclusion** — Cap / Sonec / World / `ab_agent_*` ids never enter SFT or RFT fuel (`sonec.eval.sealed`).
- **Author** — product identity is sonec by Suryanshu Nabheet.

Scripts under `scripts/` are the long-running entrypoints. `grpo-lite` remains rejection-and-SFT on MLX, not policy-gradient GRPO. Heavy live rollout groups (`G>4` or `n>16`) are refused on laptops.

CI: `.github/workflows/ci.yml` (push/PR) · Daily: `.github/workflows/daily.yml` (06:00 UTC) uploads `DAILY_STATUS.*` as workflow artifacts (no auto-commits).
