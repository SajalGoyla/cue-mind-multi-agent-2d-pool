# Role-specific fine-tuning (LoRA, Qwen 2.5 3B): plan (written before any training)

**Question.** Prompting showed no team benefit at 3B or at 14B ([`RESULTS_SCALE_14B.md`](RESULTS_SCALE_14B.md)).
The remaining objection is that the roles were never trained. Here each agent gets its own LoRA
adapter, trained on its own part of Stat's objective. SA and the team learn from the same
positions and the same information, so the comparison is between one trained model and a team of
trained models.

This is supervised fine-tuning: each role's reward is turned into labels. There is no RL on game
outcomes, because a win or loss arrives only after about 15 shots, which is too sparse to learn
from in the time we have.

## 1. What each adapter learns

Stat's objective splits exactly into three parts:

    EV = pot chance  +  0.5 × (pot chance × next-shot ease)  −  risk
         [offense]          [position]                          [risk: scratch, foul, opponent's chances]

| Adapter | Input (exact prompt used in play) | Target (frozen v2 output schema) |
|---|---|---|
| SA | SA prompt | `shot_id` = highest EV; `rationale` lists the three role top-3s and the best overall, so SA gets the same information as the team |
| Offense | offense specialist prompt | top 3 by pot chance |
| Position | position specialist prompt | top 3 by pot chance × next-shot ease |
| Risk | risk specialist prompt | top 3 by lowest risk |
| Coordinator | coordinator prompt with nominations built from the role labels; only positions where the three first picks differ (as in play) | `shot_id` = highest EV among the nominated shots; `followed` = roles that nominated it |

Reasons and rationales are short templates. They never contain forecast numbers, which the
models cannot see.

**Checked on the existing logs:**
- Recomputing EV from the stored forecasts reproduces Stat's choice in 5,136 of 5,136 logged
  decisions, so the labels are exact.
- With perfect role models, Stat's best shot is in the specialists' shortlists in 99.9 % of
  positions.
- The three first picks agree in 25.7 % of positions, and in every such case the agreed shot is
  Stat's best.

So the team's structure does not limit it. The ceiling is the same for SA and MA: playing like
Stat, about 50 % against Stat.

## 2. Data (no test-seed positions in training)

- **Training positions:** from non-test seeds only.
  - 3,404 positions already logged (seeds 8000–8502; positions from Stat, B1, SA and MA games).
  - New Stat-vs-Stat games on seeds 20000–20269, zero noise, about 3,400 positions.
  - Each adapter trains on the same 4,000 positions, sampled from about 6,800.
- **Gate positions:** about 380, from new seeds 20270–20299. Never trained on.
- **Test:** seeds 9000–9029, both seat orders, zero noise, exactly as in every earlier run.
- **Prompt rebuilding:** prompts are rebuilt from logs with the same code the policies use (the
  last 3 shots as history). A test checks the rebuilt prompts against the prompts that SA and MA
  actually logged, character for character, before any training.

## 3. Training and serving (identical for all five adapters)

**Training settings:**
- LoRA rank 16, alpha 32, dropout 0.05, all linear layers.
- Learning rate 1e-4, cosine schedule, 1 epoch, effective batch 16, maximum length 3,072 tokens.
- Loss on the answer tokens only, bf16, seed 0.
- Checkpoint every 100 steps.

**Serving:** each adapter is merged into the base model, converted to GGUF, quantized to the same
quantization as the Ollama base model, and served by Ollama with the base model's template and
parameters. Compared with the earlier 3B runs, only the weights change.

**Unchanged:** prompts (`prompts-v2`), menu, Stat, schemas and game code.

## 4. Gate before any game

On the gate positions, through the real policy code:

- **Main criterion:** SA-LoRA must pick Stat's exact shot in at least 35 % of positions. Base 3B
  is measured on the same positions for comparison; earlier runs suggest 15–18 %.
- **Also reported:** each specialist's agreement with its own role label.

If the gate fails, we stop and report that. No games are played.

## 5. Games and metrics

- **Games:** Stat vs SA-LoRA and Stat vs MA-LoRA, seeds 9000–9029, both seats, zero noise: 120
  games.
- **Metrics:** the same three as before. Win rate against Stat (Wilson CI); MA − SA paired per
  seed (bootstrap CI, sign test); calls and seconds per decision. Training GPU-hours per system
  are added to cost, since SA has 1 adapter and MA has 4.
- **Final table:** rows are 3B prompted, 14B prompted, 3B trained; columns are SA and MA.

## 6. Predictions (stated before training)

1. **Gate:** SA-LoRA agrees with Stat's exact shot in ≥ 35 % of gate positions.
2. **Training helps:** both trained systems win more against Stat than their prompted 3B versions
   (SA 21.7 %, MA 25.0 %).
3. **Team effect:** MA − SA stays within ±0.16 wins per seed. If MA − SA is positive with a 95 %
   interval above zero, the conclusion becomes "teams pay off once the roles are trained".

## 7. Code changes (branch `lora-3b`)

1. MA can use a different model per role (`role_models` in the config; the default behaviour is
   unchanged), with a unit test.
2. `src/cuemind/train/`: labels from the stored forecasts, prompt rebuilding from logs, the
   dataset builder, and a test that rebuilt prompts match the logged prompts.
3. `experiments/train_lora.py`, `experiments/gate_lora.py`, `experiments/configs/v2_lora3b.yaml`.
4. `gcp/`: `launch.sh` (local), `pipeline.sh` (on the VM), `teardown.sh` (local).

## 8. Running everything on GCP in one launch

**Machine:** one `g2-standard-8` VM with 1 × L4 (quota allows one GPU), a 200 GB disk and no
public IP (org policy). SSH goes through IAP; downloads go through Cloud NAT. The project is
`cuemind-516017`.

**Preemption:** an on-demand VM is tried first. It is not preempted and restarts on its own after
host maintenance. A spot VM is used only if no on-demand L4 is available. In that case Cloud
Scheduler starts the VM every 10 minutes if it has been stopped, so the run does not depend on a
laptop.

**Resuming:** the VM's startup script runs `pipeline.sh`. Each stage writes a done-marker and
uploads its outputs to a Cloud Storage bucket. After any restart, the pipeline continues from the
first unfinished stage, and training continues from its last checkpoint. Progress can be checked
from anywhere with `gcloud storage cat gs://<bucket>/progress.txt`.

| Stage | Work | Time (estimate) |
|---|---|---|
| 0 | Setup: code bundle, Python environment, training libraries, llama.cpp, Ollama, base models | 20 min |
| 1 | 270 + 30 Stat-vs-Stat games on new seeds, 8 workers | 35 min |
| 2 | Labels, datasets, prompt-match check | 5 min |
| 3 | Train 5 adapters | 4–5 h |
| 4 | Merge, convert, quantize, register 5 Ollama models | 45 min |
| 5 | Gate (base 3B and trained models on held-out positions); stop if it fails | 30 min |
| 6 | 4-game smoke test, then the 120 games | 1.5–2 h |
| 7 | Analysis, upload, VM shuts itself down | 10 min |

The total is about 8–9 hours.

**Smoke pass first:** before the full run, the whole pipeline runs once in miniature (`SMOKE=1`):
6 games, 60 examples, 20 training steps, 20 gate positions and 2 games. It takes about an hour
and catches failures cheaply.

**Teardown:** after the results are downloaded, everything is deleted: the VM and disk, NAT,
router, firewall rule, scheduler job and bucket.

## 9. Cost and schedule

**Cost:**
- On-demand L4 VM: about $0.85 per hour × about 10 hours (smoke pass plus full run) ≈ $9.
- Disk, NAT and storage: about $2.
- Total about $11–13. A spot VM would cost about $5 but would restart more often.
- Spending cap: $30.

**Schedule:**
- Nov 28: code and local tests.
- Nov 29: smoke pass, then the full run overnight.
- Nov 30: analysis and write-up.
- Hard stop: if the games are not running by Dec 3, this is dropped and the presentation uses the
  3B/14B results.

## 10. Limitations (to state in the report)

- **The labels are Stat's own objective,** so the trained models learn to imitate the reference
  player. The ceiling is about 50 % against Stat.
- **Training positions come mostly from Stat's own play,** while in testing the models face
  positions reached after weaker LLM play. The B1, SA and MA positions from non-test seeds only
  partly cover this.
- **MA's adapters use 4× the training compute of SA's;** this is reported as part of cost.
