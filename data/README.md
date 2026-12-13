# Data

There is no external dataset. All data comes from games played in the pooltool simulator from fixed seeds.

| Data | Where | How it is made |
|---|---|---|
| Game results (one line per game) | `results/<experiment>/games.jsonl` | `python experiments/run_tournament.py --config experiments/configs/<experiment>.yaml` |
| Settings used | `results/<experiment>/config_used.json` | written by each run |
| Per-decision logs: table, menu, prompts, choice, outcome | `results/raw_logs_*.zip`; restore with `python scripts/unzip_raw_logs.py` | written by each run |
| Fine-tuning data | on Google Drive (link in the main README), or rebuilt from `results/raw_logs_lora_datagen.zip` and other logs | `experiments/build_sft_data.py`; steps in `gcp/pipeline.sh` |
| Demo positions and games | `demo/sample_inputs.json`, `demo/games/` | positions by hand, games copied from the logs |

**Seeds.** Reported games use 9000-9059, prompt development 8500-8502, the bot pilot 8000-8029, fine-tuning data and held-out positions 20000-20299, and the memory pilot 30000-30019. No fine-tuning position comes from the reported seeds.

The v1 positions benchmark is preserved under the tag `v1-positions-benchmark`.
