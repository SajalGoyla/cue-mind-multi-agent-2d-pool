# Model-size ladder with Qwen2.5-32B (plan, branch `stat-plus`)

Written before any 32B game. Follows `docs/plans/PLAN_SHOT_TEST.md` and `docs/RESULTS_SCALE_14B.md`.

## 1. Where things stand (3B)

| Result | Number |
|---|---|
| Stat+ `exact` vs Stat, all seed sets (7000-7029, 9000-9029, 10000-10099; 318 games) | **67.3% [62.0, 72.2]**: a better player than Stat exists on this menu |
| ... of which seeds 9000-9029 | 51.7% [39, 64] (the hardest set to gain on) |
| 3B `sa_test` / `ma_test` vs Stat (seeds 9000-9029) | 48% / 45%: no gain from the tool |
| 3B with the tool: picks the best-tested shot | SA 56%, MA 52% of decisions |
| 3B with the tool: Stat's top shot among those tested | SA 74%, MA 78% |
| Learnability of `exact` from the prompt alone | 83.6% < Stat's formula 86.2%: LoRA on `exact` labels cannot beat Stat |

The tool gives the agents the information `exact` uses; the 3B model fails to use it (half its
final choices ignore the best test result). That is a capability limit a larger model should not have.

## 2. Setup

Only the model changes: Qwen2.5-32B-Instruct (Ollama, Q4_K_M), one L4 GPU on GCP (the project
allows one GPU at a time; quota increases were denied). Same prompts, menus, reference players and
code as the 3B runs. Seeds 9000-9059 (60 seeds, both seats: 120 games per system), zero playing noise.

| # | Experiment (config) | Systems | Opponent | Question |
|---|---|---|---|---|
| 1 | shot-test tool (`s32_shot_test`) | `sa_test`, `ma_test` | Stat | Can LLM agents with the tool beat Stat? Does the team beat the single agent? |
| 2 | v3 condition A (`s32_v3a`) | `sa`, `ma` | Rule | Does the team beat the single agent when the agents reason from geometry and hints? |
| 3 | v3 condition B (`s32_v3b`), if time allows | `sa`, `ma` | Stat | Same without the tool (forecasts only) |

Reference for experiment 1: `statp_exact` and `statp_exact6` on the same 60 seeds (bots, run locally).
Pipeline: `gcp/pipeline_scale.sh` (smoke check of each experiment first; resumable; stops the VM
when done or at a 140-hour runtime cap, about $130 of the $150 budget).

## 3. Predictions (written now)

1. 32B with the tool picks the best-tested shot in ≥ 80% of decisions (3B: 52-56%).
2. Experiment 1: `sa_test` and `ma_test` both above 3B (48%, 45% on seeds 9000-9029); on 60 seeds,
   about 55-62% vs Stat, close to `statp_exact6` on the same seeds. Beating Stat significantly
   (CI above 50%) is possible but not expected from 120 games, since 9000-9029 have little headroom.
3. MA vs SA: within ±5 points in experiments 1 and 3 (the final step is reading test results,
   which a single agent does as well as a coordinator). In experiment 2, MA ≥ SA by 0-10 points
   (3B: +12, not significant).

## 4. What would count as success

- `ma_test` (or `sa_test`) beats Stat with the CI above 50%: LLM agents with a simulation tool beat
  the simulation player.
- `ma` beats `sa` (paired per seed, CI above 0) in any experiment: the team adds value at 32B.
- Otherwise: the ladder (3B → 14B → 32B) shows whether model size, not team structure, is what
  closes the gap. That is still a clear conclusion.
