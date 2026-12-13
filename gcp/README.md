# Cloud GPU runs (GCP)

The 14B and 32B games, the game-memory pilot and the LoRA fine-tuning ran on one Google Cloud VM with an NVIDIA L4 (24 GB), because they do not fit an 8 GB laptop GPU. **You do not need these scripts** to run the demo, the tests or the analysis: every result they produced is committed under `results/`.

Each pipeline is **resumable**. A finished stage leaves a marker, training resumes from its last checkpoint and games already played are kept. That makes spot (preemptible) VMs safe: when one is stopped, `startup.sh` resumes the pipeline on the next boot.

## Prerequisites

- A GCP project with billing, the Compute Engine API and an L4 GPU quota of 1.
- `gcloud` signed in (`gcloud auth login`). Run every script **locally from the repository root**; only `startup.sh` and the `pipeline*`/`setup_vm*` scripts run on the VM.
- No key file is needed or committed: the scripts use your `gcloud` login.

| Run | Time on one L4 | Cost (spot) |
|---|---|---|
| 32B games (`pipeline_scale.sh`) | about 38 hours | about $15-20 |
| LoRA fine-tuning and its games (`pipeline.sh`) | about 23 hours | about $20 |

## Typical use

```bash
PROJECT=<your-project> bash gcp/launch.sh                                    # LoRA fine-tuning pipeline
PROJECT=<your-project> bash gcp/launch_scale.sh                              # 32B games
PROJECT=<your-project> PIPELINE=gcp/pipeline_pilot.sh bash gcp/launch.sh     # game-memory pilot
PROJECT=<your-project> bash gcp/fetch.sh                                     # copy results into results/
PROJECT=<your-project> bash gcp/teardown.sh --bucket                         # delete the VM, network and bucket
```

Progress is written to `gs://<bucket>/progress.txt`. Always run `teardown.sh` when a run is done, or the VM keeps costing money.

## Scripts

| Script | Runs on | What it does |
|---|---|---|
| `launch.sh` | laptop | Creates bucket, network, firewall rule and a spot L4 VM (tries several zones), uploads the pipeline. Default: `pipeline.sh` |
| `launch_scale.sh` | laptop | Same for the 32B runs (`pipeline_scale.sh`), no adapter upload |
| `startup.sh` | VM | Boot script: fetches the latest pipeline from the bucket and runs it as a systemd service |
| `setup_vm.sh` | VM | One-time setup for fine-tuning: Python environments, llama.cpp, base weights, Ollama |
| `setup_vm_scale.sh` | VM | One-time setup for the 32B runs: Python environment and Ollama with the 32B model |
| `pipeline.sh` | VM | v3-B LoRA pipeline: build data, train one adapter per role, convert to GGUF, gate check, games, analysis |
| `pipeline_scale.sh` | VM | 32B games: smoke checks, shot-test tool vs Stat, then the other 32B conditions |
| `pipeline_pilot.sh` | VM | Game-memory pilot (`pilot_mem_*` configs) |
| `pipeline_lora3b.sh`, `analysis_lora3b.sh` | VM | **Historical**: the first LoRA run ([`docs/RESULTS_LORA_3B.md`](../docs/RESULTS_LORA_3B.md)), kept for the record |
| `convert_one.sh` | VM | Merges one adapter into Qwen2.5-3B-Instruct, converts to GGUF, quantizes and registers it in Ollama |
| `check_games.py` | VM | Checks a short run before the main run: every game finished, few LLM fallbacks |
| `analysis.sh` | VM | Collects training logs, zips raw game logs and runs `experiments/analyze_ft_v3b.py` |
| `alerts_scale.sh` | laptop | Optional email alerts for pipeline events |
| `fetch.sh` | laptop | Copies results, raw-log archives and small artifacts from the bucket into `results/` |
| `teardown.sh` | laptop | Deletes everything `launch*.sh` created; `--bucket` also deletes the bucket |

Plans for these runs: [`docs/plans/`](../docs/plans/). Results: [`docs/RESULTS_SCALE_32B.md`](../docs/RESULTS_SCALE_32B.md), [`docs/RESULTS_LORA_V3B.md`](../docs/RESULTS_LORA_V3B.md), [`docs/RESULTS_MEMORY_PILOT.md`](../docs/RESULTS_MEMORY_PILOT.md).
