# CueMind: Multi-Agent LLM Strategic Decision-Making for 2D Pool

Course project for **COMS E6998-007: Introduction to LLM Based Generative AI Systems** (Columbia University, Fall 2026).

**Team:** Sajal Kumar Goyla · Shambhawi Bhure · Alimurtaza Mustafa Merchant

> **Main results:** [`results/headline.md`](results/headline.md). The sections below describe the basic setup (v2); later experiments add forecasts in the prompt, memory, larger models, LoRA fine-tuning and a shot-test tool. The first version (positions benchmark) is under the tag `v1-positions-benchmark`.

## Question

Given the same shot menu, and without simulated forecasts, does a **team** of specialised LLM agents play better eight-ball than a **single** LLM agent? Both play full games in the [pooltool](https://github.com/ekiefl/pooltool) physics simulator against the same simulation-based reference player. Secondary: what does the team cost in calls, tokens and time?

## How a shot is decided

1. **Shot generator (code):** every possible direct pot × 3 speeds × 3 spins, plus safe shots, is forecast 3 times with realistic stroke errors; the top 15 are kept (every legal ball represented) and shuffled.
2. **Players:**
   - **Stat** (reference) picks using the forecasts.
   - **SA** (single agent) sees only geometry (ball, pocket, speed, spin, cut angle, difficulty) and picks one shot.
   - **MA** (team): Offense, Position and Safety specialists each nominate their 3 best shots; if all three put the same shot first it is played, otherwise a coordinator chooses among the nominations.
3. **pooltool** plays the shot (with or without stroke noise) and the 8-ball rules decide the outcome.

All LLM agents use **Qwen 2.5 3B Instruct**, running locally with Ollama.

## Repository layout

```
src/cuemind/
  sim/          table state, stroke execution, noise, trajectories
  game/         8-ball rules, break, ball in hand, game runner
  candidates/   shot generation, forecasting, the v2 menu (menu_v2.py), descriptions
  policies/     Stat (search_bot.py), B1, single agent, multi-agent, registry
  agents/       LangGraph team graph (shortlists → coordinator)
  llm/          Ollama client, response cache, schemas, prompts (prompts/*.md)
  eval/         tournaments, metrics, statistics
  viz/          2D table rendering
  demo/         archived-log reading, the duels, table rendering, the deck's theme
demo/           the demo (app.py, tab_duel.py, media/), the exploratory app, positions and games
experiments/    run_tournament.py, analyze.py, pick_demo_moment.py,
                build_demo_media.py, configs/
scripts/        check_llm.py, run_queue.py, ollama_watchdog.py
docs/           PLAN_V2.md, architecture, decisions, progress log
tests/          unit, integration and demo smoke tests
```

## Setup

Prerequisites: Python 3.12, [uv](https://github.com/astral-sh/uv), [Ollama](https://ollama.com).

```bash
uv venv --python 3.12 .venv
uv pip install --python .venv/Scripts/python.exe -r requirements.txt \
    --extra-index-url https://archive.panda3d.org/simple/ --prerelease=allow --index-strategy unsafe-best-match
uv pip install --python .venv/Scripts/python.exe -e .
cp .env.example .env

ollama pull qwen2.5:3b-instruct
OLLAMA_NUM_PARALLEL=2 ollama serve      # PowerShell: $env:OLLAMA_NUM_PARALLEL="2"; ollama serve
```

On macOS/Linux use `.venv/bin/python`. On Windows set `PYTHONUTF8=1`. The first simulation after installing takes up to a minute (Numba compiling).

## Quick start

```bash
pytest -q                                   # all tests, offline (fake LLM)
python scripts/check_llm.py                 # one live single-agent and one team decision
streamlit run demo/app.py                   # the demo: two duels, single agent vs team
streamlit run demo/explore_app.py           # developer app: live decisions, replays, all results
```

### The demo

Two tabs, about three minutes, scripted act by act in [demo/README.md](demo/README.md).

Each tab takes one game, stops at a position late in it that **both** the single agent
and the team reached with the same balls on the table and the same menu of legal shots,
and shows what each did with it and how differently the game then ended.

1. **Fine-tuned 3B.** Sixteen identical shots, then the same stroke played at two
   speeds: identical aim, identical spin, cue speed 4.0 against 1.5. One pots and wins;
   one leaves the ball short and loses.
2. **32B with the shot-test tool.** Both sides play shots in the simulator before
   choosing, and get the same measurements. The single agent plays the best thing it
   measured and runs out. The team had tested two better shots and played the consensus
   pick instead — at twice the model calls.

It replays the archived per-shot logs and shows tables rendered ahead of time, so it
needs no model, no GPU, no network and no physics engine. The moments are chosen by
`experiments/pick_demo_moment.py` against published criteria, and a test asserts the
committed choice is still what that rule selects.

### The exploratory app

`demo/explore_app.py` is the developer-facing one: make a live decision against a local
model (needs Ollama), replay recorded games shot by shot, compare all fourteen systems
on one seed, and read the results tables. With Ollama the first decision takes about a
minute while the model loads, so make one before presenting; after that 3B decisions
took about 2 s single-agent and 8 s for the team. Live mode uses the prompted 3B model
without forecasts or the tool; the 32B and fine-tuned agents are replays only.

### Hardware and cost

The demo and the 3B runs work on a laptop GPU with 8 GB (free, no API key). The bot-only runs need just a CPU. The 32B runs used one cloud L4 GPU (24 GB) for about 38 hours, roughly $15-20; the fine-tuning run cost about $20.

## Running the study

| Step | Command | Notes |
|---|---|---|
| Pilot (bots only) | `python experiments/run_tournament.py --config experiments/configs/v2_pilot.yaml` | CPU only |
| Floor check, prompt dev, main run, analysis | `python scripts/run_queue.py --concurrency 2 --watchdog-mb 3000` | GPU + CPU; resumable; keeps Windows awake; restarts Ollama if its memory grows |
| Main results, all experiments | `python experiments/analyze_headline.py` | no GPU or raw logs needed; writes `results/headline.md` and `results/figures/headline_win_rates.png` |
| Analysis of the v2 and v3 runs | `python experiments/analyze.py` | unzip `raw_logs_v2.zip` and `raw_logs_v3.zip` first; writes `results/summary.md` and `results/figures/` |

Every run resumes where it stopped: finished games in `results/<exp>/games.jsonl` are skipped.

### Later experiments

| Experiment | Config or script | Write-up |
|---|---|---|
| Equal information (v3) | `v3a_main.yaml`, `v3b_main.yaml` | `docs/RESULTS_V3.md` |
| Memory, 14B, LoRA | `gcp/` pipelines (GPU VM) | `docs/RESULTS_MEMORY_PILOT.md`, `docs/RESULTS_SCALE_14B.md`, `docs/RESULTS_LORA_V3B.md` |
| Shot-test tool, 3B | `shot_test.yaml` | `docs/PLAN_SHOT_TEST.md` |
| 32B with and without the tool | `s32_shot_test.yaml`, `s32_v3a.yaml`, `s32_v3b.yaml` (about 24 GB of GPU memory) | `docs/RESULTS_SCALE_32B.md` |
| Rule vs Stat, Stat+ bots | `rule_vs_stat.yaml`, `s32_ref.yaml`, `exact_100.yaml` (CPU only) | `docs/RESULTS_SCALE_32B.md` |

### Raw logs

Per-decision logs (prompts, choices, shots) are in `results/raw_logs_*.zip`. Unzip an archive from the repository root to restore `results/<exp>/raw/`; `raw_logs_lora_datagen.zip` goes into `results/lora_datagen/`. The demo does not need them: its games are in `demo/games/`. The fine-tuned LoRA adapters (685 MB) are not in git.

## Troubleshooting

| Problem | Fix |
|---|---|
| `No solution found ... panda3d` during install | Use the Panda3D archive index flags shown above |
| `UnicodeEncodeError` on Windows | `set PYTHONUTF8=1` |
| `connection: is ollama serve running` | Start `ollama serve` and pull the model |
| Runs stop for low memory | Lower `--concurrency`; keep `OLLAMA_NUM_PARALLEL=2`; the queue's watchdog restarts Ollama when it grows |
| `Assertion failed: thread != nullptr ... threadWin32Impl.cxx` at exit | Harmless Panda3D message at interpreter shutdown |

## Known limitations

- The main results use no playing noise, one model family (Qwen 2.5) and 120 games per system (about ±9 points).
- A shot test shows the exact result of a shot, which Stat never sees. A bot with the same tests does as well as the best LLM agent.
- Re-running an LLM experiment gives similar, not identical, games: sampling is seeded, but output can differ between GPUs and Ollama versions. The logs of our games are included.

## Credits

Physics: [pooltool](https://github.com/ekiefl/pooltool) (Apache-2.0, E. Kiefl). Orchestration: LangGraph. Models: Qwen 2.5 Instruct (3B, 14B, 32B) via Ollama.

## References

1. E. Kiefl. *Pooltool: A Python package for realistic billiards simulation.* JOSS 9(101):7301, 2024.
2. P. Patra and D. Kumar. *PoolBench.* ICML 2026 Workshop on New Frontiers in Game-Theoretic Learning.
3. C. Archibald et al. *Computational pool: A new challenge for game theory pragmatics.* AI Magazine 31:33–41, 2010.
4. A. P. Smit et al. *Should we be going MAD?* ICML, PMLR 235, 2024.
5. S. Memery et al. *CueTip: An interactive and explainable physics-aware pool assistant.* arXiv:2501.18291, 2025.
