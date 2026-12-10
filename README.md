# CueMind: Multi-Agent LLM Strategic Decision-Making for 2D Pool

Course project for **COMS E6998-007: Introduction to LLM Based Generative AI Systems** (Columbia University, Fall 2026).

**Team:** Sajal Kumar Goyla · Shambhawi Bhure · Alimurtaza Mustafa Merchant

CueMind lets LLM agents play eight-ball in the [pooltool](https://github.com/ekiefl/pooltool) physics simulator. We ask whether a **team** of specialised agents chooses better shots than a **single** agent, and which techniques (information, memory, model size, fine-tuning, a simulation tool) help them keep up with a simulation-based player.

**Contents:** [Results](#results) · [How it works](#how-it-works) · [Setup](#setup) · [Run the demo](#run-the-demo) · [Reproduce the experiments](#reproduce-the-experiments) · [Tests](#tests) · [Troubleshooting](#troubleshooting) · [Limitations](#limitations)

## Results

Win rate against **Stat**, our simulation-based reference player. 50% means level with Stat.

![Win rates against Stat](results/figures/headline_win_rates.png)

- **Best performance:** a single 32B agent that can test shots in the simulator wins 62.5% [54, 71]. A bot without an LLM that runs the same tests does about as well (60%).
- **Best value:** a fine-tuned 3B single agent plays level with Stat (54% [45, 63]).
- **No significant gain in wins** from a team instead of one agent, from game memory, or from a bigger model alone.

Final report: [`docs/report/cuemind_report.pdf`](docs/report/cuemind_report.pdf). All numbers and intervals: [`results/headline.md`](results/headline.md). Failure cases and example games: [`docs/ANALYSIS_GAMES_V3B.md`](docs/ANALYSIS_GAMES_V3B.md).

## How it works

1. **Code builds a menu** of up to 15 shots: direct pots at 3 speeds and 3 spins, plus safeties.
2. **A player picks one shot** from the menu.
3. **pooltool plays it**, and the 8-ball rules decide what happens next.

| Player | How it chooses |
|---|---|
| **SA** (single agent) | One LLM call |
| **MA** (team) | Offense, position and safety specialists each nominate 3 shots. If all three rank the same shot first, it is played; otherwise a coordinator chooses. |
| **SA / MA with the shot-test tool** | Shortlist shots, try up to 6 in the simulator, then choose |
| **Stat** (no LLM) | Simulates every shot 3 times with small stroke errors and plays the best by a fixed formula |
| **Rule** (no LLM) | Fixed formula on geometry and physics hints, no simulation |

More detail: [`docs/architecture.md`](docs/architecture.md). Reasons for the main design choices: [`docs/decisions.md`](docs/decisions.md).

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
  demo/         archived-log reading, the duels, table rendering, the deck's theme
demo/           the demo (app.py, tab_duel.py, media/), the exploratory app, positions and games
experiments/    run_tournament.py, analyze.py, pick_demo_moment.py,
                build_demo_media.py, configs/
gcp/            cloud GPU pipelines (14B, 32B, memory, LoRA)
scripts/        live model check, long-run queue, ollama_watchdog.py
results/        game results, figures, raw log archives
docs/           report/, architecture, decisions, plans and write-ups
data/           where the data comes from
tests/          unit, integration and demo smoke tests
```

## Setup

**You need** Python 3.12, [uv](https://github.com/astral-sh/uv), and [Ollama](https://ollama.com) for live LLM decisions. No API key or paid service is needed.

| To run | Hardware | Cost |
|---|---|---|
| Demo replays, offline mode, bot games, main analysis | CPU | free |
| Live demo, 3B experiments | GPU with 8 GB (tested on an RTX 4060 laptop) | free |
| 32B experiments | GPU with 24 GB (one cloud L4, about 38 hours) | about $15-20 |
| LoRA fine-tuning and its games | one cloud L4, about 23 hours | about $20 |

**1. Install** (tested on Windows 11). Run from the repository root.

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

Settings are optional. [`.env.example`](.env.example) lists them; set them as environment variables, because the code does not read a `.env` file.

## Run the demo

```bash
streamlit run demo/app.py
```

The app opens at http://localhost:8501. Two tabs, about three minutes, scripted act by
act in [demo/README.md](demo/README.md).

Each tab takes one game, stops at a position late in it that **both** the single agent
and the team reached with the same balls on the table and the same menu of legal shots,
and shows what each did with it and how differently the game then ended. Every tab runs
four steps: the shared position, the two decision pipelines drawn top-down, the two
strokes as animations, then the rest of the game.

1. **Fine-tuned 3B.** Thirteen identical shots, then the same pot played at two speeds:
   same ball, same pocket, identical aim and spin, cue speed 2.5 against 1.5. *Both pot
   it.* The cue ball stops 17 cm apart, and from one of those places the table runs out
   in four balls while from the other the next-but-one shot is missed and the game is
   gone.
2. **32B with the shot-test tool.** Both sides play shots in the simulator before
   choosing, and get the same measurements. The single agent plays the best thing it
   measured and runs out. The team had tested two better shots and played the consensus
   pick instead - at twice the model calls.

Under each pipeline the app also shows what Stat, the simulation-based reference player,
would have played from the same menu. In both duels the single agent lands on Stat's
first choice and the team does not.

It replays the archived per-shot logs and shows tables rendered ahead of time, so it
needs no model, no GPU, no network and no physics engine. The moments are chosen by
`experiments/pick_demo_moment.py` against published criteria, and a test asserts the
committed choice is still what that rule selects.

## The exploratory app

```bash
streamlit run demo/explore_app.py
```

The developer-facing one, and where live decisions live.

1. **Decide a shot.** In the sidebar, choose *Local model (Ollama)*. Pick one of the four sample positions ([`demo/sample_inputs.json`](demo/sample_inputs.json)) and click *Run single agent and multi-agent*. You see each system's choice and reason, the specialists' nominations, and Stat's choice. Select one and click *Play shot* to animate it. *Offline (fake LLM)* needs no model, but its choices come from a simple stand-in.
2. **Replay a game.** Games 1 to 5 start from the same table. Move the slider and click *Animate this shot*. Games 1 and 2 also show which shots the agents tested. We chose these games as examples; they are not typical results.
3. **Results.** The main table, the effect of each change, and figures.

**Speed:** the first live decision can take about a minute while the model loads, so make one before presenting. After that, 3B decisions took about 2 s (single agent) and 8 s (team) in our runs.

**Live or recorded:** live mode uses the prompted 3B model without forecasts or the tool. The 32B and fine-tuned agents are replays only.

## Reproduce the experiments

**Main table and figure**, from the committed game results (no GPU):

```bash
python experiments/analyze_headline.py
```

**Play games again:** every experiment is one config file.

```bash
python experiments/run_tournament.py --config experiments/configs/rule_vs_stat.yaml --out results/my_run
python experiments/run_tournament.py --config experiments/configs/rule_vs_stat.yaml --out results/my_test --seeds 2   # quick check
```

Use a new `--out` folder. Without it, the committed games count as done and nothing is played. An interrupted run continues where it stopped.

| Experiment | Configs (`experiments/configs/`) | Needs | Write-up |
|---|---|---|---|
| Rule vs Stat | `rule_vs_stat` | CPU | [`RESULTS_SCALE_32B`](docs/RESULTS_SCALE_32B.md) |
| Stat+ bots | `statplus_check`, `statplus_check2`, `exact_100`, `s32_ref` | CPU | [`RESULTS_SHOT_TEST`](docs/RESULTS_SHOT_TEST.md) |
| SA vs MA, forecasts hidden (v2) | `v2_main` | 3B | [`RESULTS_V2`](docs/RESULTS_V2.md) |
| SA vs MA, equal information (v3) | `v3a_main`, `v3b_main` | 3B | [`RESULTS_V3`](docs/RESULTS_V3.md) |
| 3B baselines in the main table | `ft_v2_sa_prompted`, `ft_v3b_sa_prompted`, `ft_v3b_ma_prompted` | 3B | [`RESULTS_LORA_V3B`](docs/RESULTS_LORA_V3B.md) |
| Game memory | `pilot_mem_*` | 3B | [`RESULTS_MEMORY_PILOT`](docs/RESULTS_MEMORY_PILOT.md) |
| Shot-test tool, 3B | `shot_test` | 3B | [`RESULTS_SHOT_TEST`](docs/RESULTS_SHOT_TEST.md) |
| 14B | `v2_scale14b` | 14B | [`RESULTS_SCALE_14B`](docs/RESULTS_SCALE_14B.md) |
| 32B, with and without the tool | `s32_shot_test`, `s32_v3a`, `s32_v3b` | 32B | [`RESULTS_SCALE_32B`](docs/RESULTS_SCALE_32B.md) |
| LoRA fine-tuning | `gcp/pipeline.sh`, then `ft_*_tuned` | cloud GPU | [`RESULTS_LORA_V3B`](docs/RESULTS_LORA_V3B.md) |

**What is recorded**

- **Settings and code version:** `results/<experiment>/config_used.json`.
- **Models:** Qwen 2.5 Instruct through Ollama (`qwen2.5:3b-instruct`, `14b`, `32b`), temperature 0.7, seeded.
- **Prompts:** `src/cuemind/llm/prompts/`. The tags `prompts-v1` to `prompts-v3` mark the frozen versions.
- **Every decision** (table, menu, prompts, answer, outcome): `results/raw_logs_*.zip`. Unzip from the repository root to restore `results/<experiment>/raw/` (the demo can then replay those games too); `raw_logs_lora_datagen.zip` goes into `results/lora_datagen/`. The other analysis scripts, such as `experiments/analyze.py`, need these logs.
- **Data and seeds:** [`data/README.md`](data/README.md).

**Limits:** new LLM runs give similar, not identical, games, because model output can differ between GPUs and Ollama versions.

**Fine-tuned LoRA adapters** are too large for git. They are in a [Google Drive folder](https://drive.google.com/drive/folders/1dTIQJohsJacZ4XANZH9hqe711dxgaZMu?usp=sharing) (sign in with a Columbia account), about 109 MB per adapter, with checksums in `SHA256SUMS.txt` and notes in its own `README.md`.

| Files on Drive | What | Config and Ollama model names |
|---|---|---|
| `v3b_sa.zip` | Fine-tuned single agent in the main table | `ft_v3b_sa_tuned`: `cuemind-sa-v3b` |
| `v3b_offense.zip`, `v3b_position.zip`, `v3b_risk.zip`, `v3b_coordinator.zip` | Fine-tuned team in the main table | `ft_v3b_ma_tuned`: `cuemind-offense`, `cuemind-position`, `cuemind-risk`, `cuemind-coordinator` |
| `v2_sa.zip` | Single agent trained without forecasts | `ft_v2_sa_tuned`: `cuemind-sa-v2` |
| `lora3b_*.zip` (four roles) | Team from the first attempt, which failed its check ([`RESULTS_LORA_3B`](docs/RESULTS_LORA_3B.md)) | not used in the main table |
| `v3b_sft_data.zip`, `lora3b_sft_data.zip` | Training data | - |

To use an adapter, unzip it, merge it into Qwen2.5-3B-Instruct with `experiments/merge_lora.py`, convert it to GGUF, and import it into Ollama under the name above. `gcp/convert_one.sh` does all of this on the cloud VM set up by `gcp/setup_vm.sh`.

## Tests

```bash
pytest -q --timeout=400
```

All tests run offline with a fake LLM and take about 9 minutes on a laptop. They cover the rules, physics, menus, agents (including invalid answers and model failures), tournaments and the demo. For a quick check of the demo alone: `pytest -q tests/smoke`.

## Troubleshooting

| Problem | Fix |
|---|---|
| `No solution found ... panda3d` during install | Use all the install flags shown above |
| PowerShell refuses to run `Activate.ps1` | `Set-ExecutionPolicy -Scope Process RemoteSigned`, then activate again |
| `UnicodeEncodeError` on Windows | `$env:PYTHONUTF8 = "1"` |
| The demo says Ollama is not reachable | Start `ollama serve`, then click the button again |
| The demo says the model is not installed | `ollama pull qwen2.5:3b-instruct` |
| A choice is marked "(fallback)" | The model gave no valid answer twice, so the easiest pot was used |
| First launch or first shot is slow | Normal: the physics code compiles once (up to a minute) |
| Port 8501 is in use | `streamlit run demo/app.py --server.port 8502` |
| A run stops for low memory | Use fewer games at once: `--workers 1` |
| `Assertion failed: thread != nullptr ...` at exit | Harmless message from Panda3D |

## Limitations

- The main results use no playing noise, one model family and 60 to 120 games per system (about ±9 points at 120).
- A shot test shows the exact result of a shot, which Stat never sees. "Beats Stat" therefore partly reflects better information.
- Stat's forecasts also choose the menu in the games against Stat.
- Simplified called-shot 8-ball rules; no bank or kick shots.

## Credits

Physics: [pooltool](https://github.com/ekiefl/pooltool) (Apache-2.0, E. Kiefl). Orchestration: LangGraph. Models: Qwen 2.5 Instruct via Ollama. Demo: Streamlit and Plotly.

## References

1. E. Kiefl. *Pooltool: A Python package for realistic billiards simulation.* JOSS 9(101):7301, 2024.
2. P. Patra and D. Kumar. *PoolBench.* ICML 2026 Workshop on New Frontiers in Game-Theoretic Learning.
3. C. Archibald et al. *Computational pool: A new challenge for game theory pragmatics.* AI Magazine 31:33-41, 2010.
4. A. P. Smit et al. *Should we be going MAD?* ICML, PMLR 235, 2024.
5. S. Memery et al. *CueTip: An interactive and explainable physics-aware pool assistant.* arXiv:2501.18291, 2025.
