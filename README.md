# CueMind: Multi-Agent LLM Strategic Decision-Making for 2D Pool

[![tests](https://github.com/SajalGoyla/cue-mind-multi-agent-2d-pool/actions/workflows/tests.yml/badge.svg)](https://github.com/SajalGoyla/cue-mind-multi-agent-2d-pool/actions/workflows/tests.yml)

Course project for **COMS E6998-007: Introduction to LLM Based Generative AI Systems** (Columbia University, Fall 2026).

**Team:** Sajal Kumar Goyla (sg4607) · Shambhawi Bhure (sb5185) · Alimurtaza Mustafa Merchant (amm2640)

**[Presentation slides](https://docs.google.com/presentation/d/1ZsPOk9LGUBVwg_IoEYlBy368D_vCDwHUepeKuvZl7dY/edit?usp=sharing)** · **[Demo video](https://drive.google.com/file/d/1-2oylbWZyNYXRkm3hqWdlmvXf2GcRDIp/view?usp=sharing)** · **[Final report (PDF)](docs/report/cuemind_report.pdf)**

CueMind lets LLM agents play eight-ball in the [pooltool](https://github.com/ekiefl/pooltool) physics simulator. Code does the physics and the LLM chooses the shot. We ask whether a **team** of specialised agents chooses better shots than a **single** agent with the same information, and which techniques (simulator information, memory, model size, fine-tuning, a simulation tool) help them keep up with a simulation-based player.

**Contents:** [Results](#results) · [Proposal vs delivered](#proposal-vs-delivered) · [How it works](#how-it-works) · [Setup](#setup) · [Demo](#demo) · [Usage examples](#usage-examples) · [Reproduce the experiments](#reproduce-the-experiments) · [Performance](#performance) · [Tests](#tests) · [Troubleshooting](#troubleshooting) · [Limitations](#limitations)

## Results

We ran three experiments, each comparing one agent with a team of four agents: **prompting only**, **fine-tuning**, and a **simulation tool**. Every system plays against **Stat** (the simulation player): no LLM, it plays the menu shot with the highest expected value. 50% means playing as well as Stat. Every bar: the same 60 table setups played from both sides (120 games), no execution noise, simulator numbers in the prompt.

![All three experiments: win rate against the simulation player](results/figures/slides_main_result.png)

### Research questions: what we expected, and what we got

| Question | Expected | Got | Evidence |
|---|---|---|---|
| **1. Does a team of specialist agents perform better than one agent?** | Yes, clearly better | **Only while agents were weak** (+4 and +8 points with prompting only); **behind once they were stronger** (−9 fine-tuned, −8 with the tool). None of the 13 paired comparisons is significant, at 3.5-3.7× the LLM calls and 6-8× the time per decision. | Experiment 1; report Table 3; [Performance](#performance) |
| **2. Does fine-tuning on the simulation player's choices help?** | Yes, both the single agent and the team improve | **Yes, both improved:** single agent 34% → 54% (+20, p = 0.017), about level with Stat; team 38% → 45% (+7). Best-shot picks on 398 unseen positions: 26% → 83%. | Experiment 2; [`docs/RESULTS_LORA_V3B.md`](docs/RESULTS_LORA_V3B.md) |
| **3. Does a simulation tool (test-playing shots) help agents beat the simulation player?** | Yes, by a good margin | **Yes, both improved:** 32B single agent 34% → 62.5% (+28, p < 0.001), above Stat; team 42% → 54% (+13). A bot without an LLM that runs the same 6 tests wins 60%. | Experiment 3; [`docs/RESULTS_SCALE_32B.md`](docs/RESULTS_SCALE_32B.md) |

**Training and the tool improved both systems; the single agent gained more each time.**

<table><tr>
<td width="33%"><img src="results/figures/slides_exp1_prompting.png" alt="Experiment 1: prompting only"><br><sub><b>Experiment 1, prompting only.</b> The team wins slightly more, at about 4× the cost; a bigger model alone adds nothing.</sub></td>
<td width="33%"><img src="results/figures/slides_exp2_finetuning.png" alt="Experiment 2: fine-tuning"><br><sub><b>Experiment 2, fine-tuning (3B).</b> Both improve; the single agent now leads by 9 points.</sub></td>
<td width="33%"><img src="results/figures/slides_exp3_tool.png" alt="Experiment 3: simulation tool"><br><sub><b>Experiment 3, simulation tool (32B).</b> The single agent beats Stat; the team trails by 8 points.</sub></td>
</tr></table>

**Why the plain LLMs lose:** in 42% of their decisions they pick the right ball and pocket but the wrong speed or spin (single agent 39%, team 45%), and the prompted team plays Stat's best shot in only 29% of decisions although its specialists nominate it in 74%. Fine-tuning removes almost all of this.

**Other findings:** a 10× bigger model alone did not help (32B prompted 34.2%, same as 3B); game memory did not help; hiding the simulator's numbers makes both systems worse (25.0% vs 34.2%); with low execution noise the team is still not better (+5 points, p = 0.39).

All numbers with intervals: [`results/headline.md`](results/headline.md) and the notebook [`notebooks/results_overview.ipynb`](notebooks/results_overview.ipynb). Failure analysis and case studies: [`docs/ANALYSIS_GAMES_V3B.md`](docs/ANALYSIS_GAMES_V3B.md). Every experiment's plan and write-up: [`docs/README.md`](docs/README.md).

## Proposal vs delivered

| In the proposal | Status | Where |
|---|---|---|
| Shared geometric shot generator for both LLM systems; pooltool simulates outcomes | Done | `src/cuemind/candidates/` |
| Single agent with the same candidate shots | Done | `src/cuemind/policies/single_agent.py` |
| Team: offense, position and safety specialists plus a coordinator (LangGraph, JSON outputs, logged trace) | Done. The safety specialist also covers foul risk. | `src/cuemind/agents/graph_multi.py`, `src/cuemind/policies/multi_agent.py` |
| Shot-execution noise | Done: no noise and low noise (about 0.25° aim, 3% speed) | `src/cuemind/sim/noise.py`; [`docs/RESULTS_V2.md`](docs/RESULTS_V2.md), [`docs/RESULTS_V3.md`](docs/RESULTS_V3.md) |
| Access to simulation feedback under a controlled budget | Done: numbers hidden vs shown, and a shot-test tool limited to 6 tests per turn, compared with a bot given the same 6 tests | `src/cuemind/policies/tool_agents.py`; [`docs/RESULTS_SHOT_TEST.md`](docs/RESULTS_SHOT_TEST.md) |
| Baselines: easiest-pot geometric bot and a search bot that simulates every candidate | Done: B1 (easiest pot), **Stat** (search bot), plus **Rule** (no simulation) | `src/cuemind/policies/` |
| Paired seeded games with sides swapped; win rate with CIs, pot success, fouls, calls, tokens, latency, cost | Done | `src/cuemind/eval/`; [notebook](notebooks/results_overview.ipynb) |
| Mid-game positions and hard cases | Done as decision-quality tests on 398 held-out positions, and the v1 positions benchmark (tag `v1-positions-benchmark`) | `experiments/eval_decisions.py` |
| Failure analysis, ablations | Done | [`docs/ANALYSIS_GAMES_V3B.md`](docs/ANALYSIS_GAMES_V3B.md), [`results/headline.md`](results/headline.md) |
| Interactive 2D demo that replays games with each agent's reasoning | Done | `demo/app.py` ([Demo](#demo)) |
| Confirm key results on an API model "if feasible" | **Changed:** open-weight Qwen 2.5 at four sizes (3B, 7B, 14B, 32B) instead, because of API quota limits and cost | [`docs/RESULTS_SCALE_32B.md`](docs/RESULTS_SCALE_32B.md) |
| Extension: critic agent | **Not built.** We spent the time on fine-tuning and the shot-test tool, which the early results pointed to. | - |
| Extension: caching to keep prompts short over long games | **Partly:** a response cache, and a game-memory pilot that gives agents the whole game so far (it did not help) | `src/cuemind/llm/cache.py`; [`docs/RESULTS_MEMORY_PILOT.md`](docs/RESULTS_MEMORY_PILOT.md) |
| Research questions | **Refined** after the proposal into the three questions above. The proposal's questions on cost, simulation access and execution noise are still answered: cost and noise in the results above and in [Performance](#performance), simulation access by experiments 2 and 3. | [Results](#results) |
| **Added beyond the proposal** | LoRA fine-tuning per agent role, the shot-test tool, stronger simulation bots (Stat+), 14B and 32B models | [`docs/README.md`](docs/README.md) |

The TA feedback (try several strategies, and follow the plan) and how we addressed it: [`docs/TA_FEEDBACK.md`](docs/TA_FEEDBACK.md).

## How it works

1. **Code builds a menu** of up to 15 shots: direct pots at 3 speeds and 3 spins, plus safeties. Each is simulated 3 times with small stroke errors.
2. **A player picks one shot** from the menu.
3. **pooltool plays it**, and the 8-ball rules decide what happens next.

| Player | How it chooses |
|---|---|
| **SA** (single agent) | One LLM call |
| **MA** (team) | Offense, position and safety specialists each nominate 3 shots. If all three rank the same shot first, it is played; otherwise a coordinator chooses. |
| **SA / MA with the shot-test tool** | Shortlist shots, test-play up to 6 in the simulator, see the results, then choose |
| **Stat** (no LLM) | Plays the best menu shot by a fixed expected-value formula over the 3 simulations |
| **Rule** (no LLM) | Fixed formula on geometry and physics hints, no simulation |

LLM answers are JSON validated against a schema. An invalid answer gets one corrective retry; a second failure falls back to the easiest pot, and the decision is marked as a fallback. More detail: [`docs/architecture.md`](docs/architecture.md). Reasons for the main design choices: [`docs/decisions.md`](docs/decisions.md).

```
src/cuemind/    shared implementation, used by the demo and the experiments
  sim/          table state, stroke execution, noise
  game/         8-ball rules, break, ball in hand, game loop
  candidates/   shot generation, forecasts, hints, menus
  policies/     all players: Stat, Rule, Stat+, SA, MA, tool agents
  agents/       LangGraph team graph
  llm/          Ollama client, cache, output schemas, prompts (prompts/*.md)
  eval/         tournaments, metrics, statistics
  train/        fine-tuning data
  viz/          2D table rendering
  demo/         demo logic: archived-log reading, the duels, table rendering, theme
demo/           the demo (app.py, tab_duel.py, media/), the exploratory app, positions and games
experiments/    tournament runner, analysis and demo-moment scripts, configs/ (one YAML per experiment)
notebooks/      results overview notebook
scripts/        live model check, raw-log restore, long-run queue, Ollama watchdog
gcp/            cloud GPU pipelines (14B, 32B, memory, LoRA); see gcp/README.md
results/        game results, figures, raw log archives
docs/           report/, architecture, decisions, plans/ and write-ups; see docs/README.md
data/           where the data comes from
tests/          unit, integration and demo smoke tests
```

## Setup

**You need** Python 3.12, [uv](https://github.com/astral-sh/uv), and [Ollama](https://ollama.com) for live LLM decisions. No API key or paid service is needed for the demo or the 3B experiments.

| To run | Hardware | Cost |
|---|---|---|
| Demo replays, offline mode, bot games, tests, analysis and notebook | CPU | free |
| Live demo, 3B experiments | GPU with 8 GB (tested on an RTX 4060 laptop) | free |
| 32B experiments | GPU with 24 GB (one cloud L4, about 38 hours) | about $15-20 |
| LoRA fine-tuning and its games | one cloud L4, about 23 hours | about $20 |

**1. Install** (tested on Windows 11; CI runs the tests on Ubuntu). Run from the repository root.

Windows (PowerShell):

```powershell
uv venv --python 3.12 .venv
.venv\Scripts\Activate.ps1
uv pip install -r requirements.txt --extra-index-url https://archive.panda3d.org/simple/ --prerelease=allow --index-strategy unsafe-best-match
uv pip install -e .
$env:PYTHONUTF8 = "1"
```

macOS / Linux:

```bash
uv venv --python 3.12 .venv
source .venv/bin/activate
uv pip install -r requirements.txt --extra-index-url https://archive.panda3d.org/simple/ --prerelease=allow --index-strategy unsafe-best-match
uv pip install -e .
```

The extra index is needed because pooltool 0.6.0 pins a Panda3D development build that is only on the Panda3D archive. For the notebook, also run `uv pip install notebook`.

**2. Get the model** (1.9 GB). Skip `ollama serve` if the Ollama app is already running.

```bash
ollama serve                        # in its own terminal
ollama pull qwen2.5:3b-instruct
```

**3. Check it** with one live single-agent and one team decision:

```bash
python scripts/check_llm.py
```

It prints the shot menu and then both choices, for example `SA: S06 fallback=False ...` and `MA: S11 fallback=False ...`. `fallback=False` means the model gave a valid answer.

### Environment settings

All settings are optional; the defaults work. [`.env.example`](.env.example) lists them with placeholder values. Set them as environment variables, because the code does not read a `.env` file. No secrets are needed, and none are committed.

| Variable | Default | Meaning |
|---|---|---|
| `CUEMIND_LLM` | `ollama` | `ollama` for the local model, `fake` for an offline stand-in (used by the tests) |
| `CUEMIND_OLLAMA_MODEL` | `qwen2.5:3b-instruct` | Model name in Ollama |
| `OLLAMA_HOST` | `http://127.0.0.1:11434` | Where Ollama listens |
| `CUEMIND_LLM_CACHE` | `results/cache/llm_cache.sqlite` | Response cache (git-ignored) |
| `PYTHONUTF8` | - | Set to `1` on Windows to avoid encoding errors |

## Demo

**Watch it:** [demo video](https://drive.google.com/file/d/1-2oylbWZyNYXRkm3hqWdlmvXf2GcRDIp/view?usp=sharing).

**Launch it:**

```bash
streamlit run demo/app.py
```

The app opens at http://localhost:8501. It replays archived game logs and shows tables rendered ahead of time, so it needs **no model, no GPU, no network and no physics engine**, and cannot stall during a presentation. The full script, act by act, is in [`demo/README.md`](demo/README.md).

**What it shows.** Two tabs, about three minutes. Each tab takes one real experiment game and stops at a position late in it that **both** the single agent and the team reached, with the same balls on the table and the same menu of shots. It then shows, in four steps: the shared position, the two decision pipelines drawn top-down (with what Stat would have played from the same menu), the two strokes as animations, and how differently the rest of the game went.

| Tab | The moment |
|---|---|
| **Fine-tuned 3B** | Thirteen identical shots, then the same pot at two speeds: same ball, pocket, aim and spin, cue speed 2.5 (single agent) against 1.5 (team). Both pot it, but the cue ball stops 17 cm apart: the single agent runs out the table, the team misses two shots later and loses. *The right ball, the wrong speed* - the study's error analysis in one picture. |
| **32B with the shot-test tool** | Both sides test shots in the simulator and get the same measurements. The single agent plays the best shot it measured and runs out; the team plays its consensus pick instead, at twice the model calls, and loses. |

These two moments are chosen by a published rule (`experiments/pick_demo_moment.py`), not by eye, and a test checks that the committed choice is still what the rule selects. Each duel shows a case where the single agent won, which matches the headline result; they are examples, not typical games.

### The exploratory app (live decisions)

```bash
streamlit run demo/explore_app.py
```

The developer-facing app. In the sidebar, choose *Offline (fake LLM)* (no model needed) or *Local model (Ollama)* for live 3B decisions.

| Tab | What you do | What it shows |
|---|---|---|
| **One seed, every system** | Pick a seed in the sidebar. | The same table played by every system, side by side. |
| **Decide a shot** | Pick one of four sample positions ([`demo/sample_inputs.json`](demo/sample_inputs.json)), click *Run single agent and multi-agent*, then select a choice and click *Play shot*. | The table, the single agent's and the team's choices with their reasons, each specialist's nominations, and Stat's choice; *Play shot* animates the shot in pooltool. |
| **Replay a game** | Pick a recorded game, move the slider, click *Animate this shot*. | Every turn of a real experiment game with each agent's reasoning, including the shots the tool agents tested. |
| **Results** | Scroll. | The main table, the effect of each change, and the figures. |

Live mode uses the prompted 3B model without the simulator's numbers or the tool; the 32B and fine-tuned agents are replays only. The first live decision can take about a minute while the model loads; after that, 3B decisions took about 2 s (single agent) and 8 s (team) on our laptop. If Ollama is not running or the model is missing, the app shows the command to fix it instead of hanging; an invalid position is listed with its problems, and a failed decision shows its error while the rest of the page keeps working.

## Usage examples

**Play a short tournament** (Rule vs Stat, one seed, both seats; about a minute on a laptop CPU):

```bash
python experiments/run_tournament.py --config experiments/configs/rule_vs_stat.yaml --out results/my_test --seeds 1 --workers 2
```

Expected output (the numbers are from our run):

```
2 games in total, 0 already done, 2 to run with 2 workers
[1/2] rule_vs_stat_stat_vs_rule_geo_none_s9000: finished winner=P2 shots=15 (0.6 min left)
[2/2] rule_vs_stat_rule_geo_vs_stat_none_s9000: finished winner=P2 shots=16 (0.0 min left)
noise   system opponent  games  win_rate    win_rate_ci  paired_mean  sign_test_p  mean_shots  pot_success  fouls_per_game ...
 none rule_geo     stat      2       0.5 (0.095, 0.905)          0.0          1.0        15.5        0.846             1.0 ...
```

`results/my_test/` then holds `games.jsonl` (one line per game), `summary.csv`, `config_used.json` and `raw/` (every decision).

**Recompute the main table and figure** from the committed results (no GPU):

```bash
python experiments/analyze_headline.py
```

**Open the analysis notebook**: `jupyter notebook notebooks/results_overview.ipynb`. It is saved with its outputs, so it can also be read on GitHub without running it.

**Use the agents from Python** (offline; set `llm="ollama"` for the real model):

```python
from cuemind.candidates.pipeline import PrepConfig, prepare
from cuemind.policies.base import DecisionContext
from cuemind.policies.registry import make_policy
from cuemind.sim.state import TableState

state = TableState(cue=(0.5, 0.6), balls={"1": (0.20, 1.70), "3": (0.75, 1.2), "4": (0.3, 0.9),
                                          "10": (0.5, 1.0), "12": (0.8, 1.7), "8": (0.3, 1.3)},
                   groups={"P1": "solids", "P2": "stripes"})
prep = PrepConfig(menu="forecast", info="forecasts")    # simulator numbers in the menu
menu = prepare(state, prep, rollout_key=("example",))   # up to 15 simulated shots
print(menu[0].shot_id, "|", menu[0].description)
ctx = DecisionContext(state=state, candidates=menu, info=prep.info)
for name in ("sa", "ma", "stat"):
    d = make_policy(name, llm="fake").decide(ctx)
    print(name, "->", d.shot_id, d.rationale)
```

Expected output (the fake LLM stands in for the model, so its choices are not meaningful):

```
S01 | Pot 3 into the top-right corner, soft speed, draw; cut 8 deg, easy geometry. over 3 realistic strokes: pots 100%, scratch 0%, foul 0%; cue ends (3.2, 4.7) upper half; next shot if I continue: moderate (0.63); opponent's chance if turn passes: none (0.00).
sa -> S01 fake single agent
ma -> S01 all three specialists ranked this shot first
stat -> S11 highest expected value (1.401)
```

Policy names: `sa`, `ma`, `sa_test`, `ma_test` (LLM agents), `stat`, `rule`, `rule_geo`, `b1` and the Stat+ variants (bots).

## Reproduce the experiments

Every experiment is one config file in `experiments/configs/`. The runner checks the config before playing and reports every problem at once (unknown policy, bad noise level, invalid menu settings).

```bash
python experiments/run_tournament.py --config experiments/configs/<experiment>.yaml --out results/my_run
```

Use a new `--out` folder. Without it, results go to `results/<exp_id>/`, where the committed games count as done and nothing is played. An interrupted run continues where it stopped.

| Experiment | Configs (`experiments/configs/`) | Needs | Write-up |
|---|---|---|---|
| Rule vs Stat | `rule_vs_stat` | CPU | [`RESULTS_SCALE_32B`](docs/RESULTS_SCALE_32B.md) |
| Stat+ bots | `statplus_check`, `statplus_check2`, `exact_100`, `s32_ref` | CPU | [`RESULTS_SHOT_TEST`](docs/RESULTS_SHOT_TEST.md) |
| SA vs MA, numbers hidden, two noise levels (v2) | `v2_main` | 3B | [`RESULTS_V2`](docs/RESULTS_V2.md) |
| SA vs MA, equal information, two noise levels (v3) | `v3a_main`, `v3b_main` | 3B | [`RESULTS_V3`](docs/RESULTS_V3.md) |
| 3B baselines in the main table | `ft_v2_sa_prompted`, `ft_v3b_sa_prompted`, `ft_v3b_ma_prompted` | 3B | [`RESULTS_LORA_V3B`](docs/RESULTS_LORA_V3B.md) |
| Game memory | `pilot_mem_*` | 3B | [`RESULTS_MEMORY_PILOT`](docs/RESULTS_MEMORY_PILOT.md) |
| Shot-test tool, 3B | `shot_test` | 3B | [`RESULTS_SHOT_TEST`](docs/RESULTS_SHOT_TEST.md) |
| 14B | `v2_scale14b` | 14B | [`RESULTS_SCALE_14B`](docs/RESULTS_SCALE_14B.md) |
| 32B, with and without the tool | `s32_shot_test`, `s32_v3a`, `s32_v3b` | 32B | [`RESULTS_SCALE_32B`](docs/RESULTS_SCALE_32B.md) |
| LoRA fine-tuning | `gcp/pipeline.sh`, then `ft_*_tuned` | cloud GPU | [`RESULTS_LORA_V3B`](docs/RESULTS_LORA_V3B.md) |

The cloud runs are described in [`gcp/README.md`](gcp/README.md).

### Experimental setup

| | |
|---|---|
| **Games** | Full eight-ball games from the break. Each seed is one table setup, played twice with the sides swapped. Main results: 60 seeds (9000-9059), 120 games per system; the 3B tool runs and v2/v3 used 30 seeds. |
| **Opponent** | Stat in the main table; Rule for the comparisons where nobody sees the simulator's numbers. |
| **Execution noise** | None in the main table, so differences come from decisions. Low noise (about 0.25° aim, 3% speed) in v2 and v3. |
| **Information** | *Numbers hidden*: geometry only. *Hints*: geometry plus physics hints without simulation. *Numbers shown*: each shot's simulated pot, foul and position chances. |
| **Models** | Qwen 2.5 Instruct through Ollama (`qwen2.5:3b-instruct`, `14b`, `32b`; 7B in the v1 benchmark), temperature 0.7, seeded. Fine-tuned: LoRA rank 16, 1 epoch, 4,000 training positions labelled by Stat's choices. |
| **Statistics** | Wilson 95% intervals for win rates; differences paired by seed with a bootstrap over seeds; sign test. |
| **Pre-registration** | Each experiment's predictions and decision rule were written before its games: [`docs/plans/`](docs/plans/). |

### What is recorded

- **Settings and code version:** `results/<experiment>/config_used.json` (config, seeds, menu settings, git commit).
- **Prompts:** `src/cuemind/llm/prompts/`. The tags `prompts-v1` to `prompts-v3` mark the frozen versions.
- **Every decision** (table, menu, prompts, answer, outcome) is in `results/raw_logs_*.zip`. Restore them with `python scripts/unzip_raw_logs.py` (or name some: `python scripts/unzip_raw_logs.py 32b v2`). The other analysis scripts, such as `experiments/analyze.py`, and the demo's *Also list games unzipped* option need these logs.
- **Data and seeds:** [`data/README.md`](data/README.md). There is no external dataset; all data comes from seeded games.

**Limits of reproduction:** bot games are exactly reproducible. New LLM runs give similar, not identical, games, because model output can differ between GPUs and Ollama versions. Cached responses replay exactly.

### Fine-tuned LoRA adapters

The adapters are too large for git. They are in a [Google Drive folder](https://drive.google.com/drive/folders/1dTIQJohsJacZ4XANZH9hqe711dxgaZMu?usp=sharing) (sign in with a Columbia account), about 109 MB per adapter, with checksums in `SHA256SUMS.txt` and notes in its own `README.md`.

| Files on Drive | What | Config and Ollama model names |
|---|---|---|
| `v3b_sa.zip` | Fine-tuned single agent in the main table | `ft_v3b_sa_tuned`: `cuemind-sa-v3b` |
| `v3b_offense.zip`, `v3b_position.zip`, `v3b_risk.zip`, `v3b_coordinator.zip` | Fine-tuned team in the main table | `ft_v3b_ma_tuned`: `cuemind-offense`, `cuemind-position`, `cuemind-risk`, `cuemind-coordinator` |
| `v2_sa.zip` | Single agent trained without the numbers | `ft_v2_sa_tuned`: `cuemind-sa-v2` |
| `lora3b_*.zip` (four roles) | Team from the first attempt, which failed its check ([`RESULTS_LORA_3B`](docs/RESULTS_LORA_3B.md)) | not used in the main table |
| `v3b_sft_data.zip`, `lora3b_sft_data.zip` | Training data | - |

To use an adapter, unzip it, merge it into Qwen2.5-3B-Instruct with `experiments/merge_lora.py`, convert it to GGUF, and import it into Ollama under the name above. `gcp/convert_one.sh` does all of this on the cloud VM set up by `gcp/setup_vm.sh`.

## Performance

**Cost per decision** (no-noise runs, 120 games each; computed in the [notebook](notebooks/results_overview.ipynb)):

| System | LLM calls (SA / MA) | Input tokens (SA / MA) | Seconds (SA / MA) |
|---|---|---|---|
| 3B, numbers shown | 1.0 / 3.7 | 2,695 / 9,540 | 2.1 / 16.1 |
| 3B fine-tuned | 1.0 / 3.7 | 2,698 / 9,971 | 1.4 / 9.4 |
| 32B, numbers shown | 1.0 / 3.5 | 2,651 / 9,318 | 10.2 / 59.8 |

The 3B runs used one laptop RTX 4060 and the 32B runs one cloud L4, so compare SA with MA within a row. The fine-tuned 3B single agent matches Stat with one call to a small model, which makes it the best value.

**What keeps runs fast and cheap:**

| Optimization | Effect | Where |
|---|---|---|
| Menu capped at 15 shots, 3 simulations each | Bounds the physics work per turn | `candidates/menu_v2.py`, `PrepConfig` |
| Physics compiled once per process (numba warm-up) | The first shot is slow once, not on every game | `sim/execute.py` (`warm_up`) |
| Games run in parallel processes | Several games at once on one machine (`--workers`) | `eval/tournament.py` |
| Resumable runs | An interrupted or preempted run never replays finished games; this made cheap spot VMs usable | `eval/tournament.py`, `gcp/` |
| SQLite response cache | Identical prompts are not sent twice; replays and re-analysis cost nothing | `llm/cache.py` |
| Team skips the coordinator when all three specialists agree | Saves one call on those decisions (46% of held-out decisions for the prompted 3B team) | `agents/graph_multi.py` |
| Prompt files read once | No repeated disk reads per decision | `llm/promptlib.py` |
| Ollama watchdog | Restarts the model server when its memory grows, so multi-day runs finish | `scripts/ollama_watchdog.py`, `scripts/run_queue.py` |
| 32B and fine-tuning on spot VMs, 3B locally | About $15-20 per cloud run instead of on-demand prices | `gcp/README.md` |

## Tests

```bash
pytest -q --timeout=400        # all 148 tests: about 7 minutes on a laptop CPU
pytest -q tests/unit           # unit tests only
pytest -q tests/smoke          # the demo alone
```

All tests run offline with a fake LLM, so no GPU or model is needed. GitHub Actions runs them (except 4 slow subprocess and demo tests) and the linter (`ruff check .`) on every push ([`.github/workflows/tests.yml`](.github/workflows/tests.yml)).

| Kind | Folder | What it covers |
|---|---|---|
| Unit | `tests/unit/` | Rules, table state, physics and noise, menus and hints, agents (prompt fairness, invalid answers, retries, fallbacks, coordinator limits), Ollama client (cache, retries, server down, model missing), statistics, fine-tuning data, config checks, raw-log restore |
| Integration | `tests/integration/` | Full games, reproducibility, mid-game starts, paired and resumed tournaments, the v3 information conditions |
| Demo | `tests/smoke/`, `tests/unit/test_demo_*.py` | Both apps run offline; every duel step renders; both sides of a duel really faced the same table and menu; every replayed stroke reproduces the logged result; the committed moments are what the published rule selects; the exploratory app explains when Ollama is down |

## Troubleshooting

| Problem | Fix |
|---|---|
| `No solution found ... panda3d` during install | Use all the install flags shown above |
| `ModuleNotFoundError: No module named 'cuemind'` | Activate the environment and run `uv pip install -e .` from the repository root |
| PowerShell refuses to run `Activate.ps1` | `Set-ExecutionPolicy -Scope Process RemoteSigned`, then activate again |
| `UnicodeEncodeError` on Windows | `$env:PYTHONUTF8 = "1"` |
| The demo says Ollama is not reachable | Start `ollama serve` (or the Ollama app), then click the button again. Offline mode and replays work without it. |
| The demo says the model is not installed | `ollama pull qwen2.5:3b-instruct` |
| A choice is marked "(fallback)" | The model gave no valid answer twice, so the easiest pot was played. Normal now and then; frequent fallbacks mean the model is overloaded or too small. |
| LLM calls time out or Ollama restarts mid-run | The client retries for about 3 minutes; for long runs use `scripts/run_queue.py`, which restarts Ollama when needed |
| First launch or first shot is slow | Normal: the physics code compiles once (up to a minute) |
| Port 8501 is in use | `streamlit run demo/app.py --server.port 8502` |
| `run_tournament.py` plays nothing | The output folder already has those games; use a new `--out` folder |
| `run_tournament.py` prints `error: ... problem(s)` | The config has a typo; the message lists each problem and the valid choices |
| An analysis script finds no raw logs | `python scripts/unzip_raw_logs.py` |
| A run stops for low memory | Use fewer games at once: `--workers 1` |
| Tests hit the timeout on a slow machine | `pytest -q --timeout=900`, or skip the 4 slow tests with `-m "not slow"` |
| `Assertion failed: thread != nullptr ...` at exit | Harmless message from Panda3D |

## Limitations

- The main results use no execution noise, one model family and 60 to 120 games per system (about ±9 points at 120).
- A shot test shows the exact result of a shot, which Stat never sees, so "beats Stat" partly reflects better information. The tool and fine-tuning were not tested with execution noise.
- A test bot without an LLM plays about as well as the best LLM agent: pool is our lab for agent design, not proof that pool needs LLMs.
- Fine-tuning copies Stat's choices, so it can match Stat but not beat it.
- Stat's forecasts also choose the menu in the games against Stat.
- Simplified called-shot 8-ball rules; no bank or kick shots. No user study.

## License and credits

Code: [MIT License](LICENSE). Physics: [pooltool](https://github.com/ekiefl/pooltool) (Apache-2.0, E. Kiefl). Orchestration: LangGraph. Models: Qwen 2.5 Instruct via Ollama. Demo: Streamlit and Plotly.

## References

1. E. Kiefl. *Pooltool: A Python package for realistic billiards simulation.* JOSS 9(101):7301, 2024.
2. P. Patra and D. Kumar. *PoolBench.* ICML 2026 Workshop on New Frontiers in Game-Theoretic Learning.
3. C. Archibald et al. *Computational pool: A new challenge for game theory pragmatics.* AI Magazine 31:33-41, 2010.
4. A. P. Smit et al. *Should we be going MAD?* ICML, PMLR 235, 2024.
5. S. Memery et al. *CueTip: An interactive and explainable physics-aware pool assistant.* arXiv:2501.18291, 2025.
