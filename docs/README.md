# Documentation

Start with the main [README](../README.md) (setup, demo, results) and the [final report](report/cuemind_report.pdf). The files below add detail.

## How the system works

| File | What it covers |
|---|---|
| [`architecture.md`](architecture.md) | How one shot is decided, module by module; the team graph; rules; reproducibility; what each later experiment added |
| [`decisions.md`](decisions.md) | Design decisions (D-001 ...) with the reason and the evidence behind each |
| [`progress_log.md`](progress_log.md) | Dated log of every run, including problems found and fixed |
| [`TA_FEEDBACK.md`](TA_FEEDBACK.md) | The TA feedback and how we addressed it |

## Experiments: plan, then result

Each experiment has a plan with its predictions and decision rule, written **before** any game was played, and a results write-up. In order:

| # | Experiment | Plan | Results |
|---|---|---|---|
| 1 | v2: SA vs MA with the simulator's numbers hidden; execution noise | [`plans/PLAN_V2.md`](plans/PLAN_V2.md) | [`RESULTS_V2.md`](RESULTS_V2.md) |
| 2 | v3: equal information (hints vs Rule; numbers shown vs Stat) | in [`decisions.md`](decisions.md) (D-031) | [`RESULTS_V3.md`](RESULTS_V3.md) |
| 3 | 14B model | [`plans/PLAN_SCALE_14B.md`](plans/PLAN_SCALE_14B.md) | [`RESULTS_SCALE_14B.md`](RESULTS_SCALE_14B.md) |
| 4 | First LoRA fine-tuning (numbers hidden; failed its gate) | [`plans/PLAN_LORA_3B.md`](plans/PLAN_LORA_3B.md) | [`RESULTS_LORA_3B.md`](RESULTS_LORA_3B.md) |
| 5 | Game memory | [`plans/PLAN_MEMORY_PILOT.md`](plans/PLAN_MEMORY_PILOT.md) | [`RESULTS_MEMORY_PILOT.md`](RESULTS_MEMORY_PILOT.md) |
| 6 | LoRA fine-tuning with the numbers shown | [`plans/PLAN_LORA_V3B.md`](plans/PLAN_LORA_V3B.md) | [`RESULTS_LORA_V3B.md`](RESULTS_LORA_V3B.md) |
| 7 | Stronger bots (Stat+) and the 3B shot-test tool | [`plans/PLAN_STAT_PLUS.md`](plans/PLAN_STAT_PLUS.md), [`plans/PLAN_SHOT_TEST.md`](plans/PLAN_SHOT_TEST.md) | [`RESULTS_SHOT_TEST.md`](RESULTS_SHOT_TEST.md) |
| 8 | 32B model, with and without the tool; Rule vs Stat | [`plans/PLAN_SCALE_32B.md`](plans/PLAN_SCALE_32B.md) | [`RESULTS_SCALE_32B.md`](RESULTS_SCALE_32B.md) |

## Analysis

| File | What it covers |
|---|---|
| [`../results/headline.md`](../results/headline.md) | Main table and the effect of each change, with intervals |
| [`../notebooks/results_overview.ipynb`](../notebooks/results_overview.ipynb) | The main results, cost per decision, noise and other metrics, with charts |
| [`ANALYSIS_GAMES_V3B.md`](ANALYSIS_GAMES_V3B.md) | Failure analysis and case studies from the decision logs |
| [`report/`](report/) | Final report (PDF and LaTeX source) and its figure script |

Older write-ups describe the state of the project when they were written; where a later experiment changed a conclusion, the later write-up says so.
