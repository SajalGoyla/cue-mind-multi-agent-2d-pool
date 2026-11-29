# Role-specific fine-tuning (LoRA, Qwen 2.5 3B): results

Plan and predictions, written before any training: [`PLAN_LORA_3B.md`](PLAN_LORA_3B.md).

**Outcome: the gate failed, so no games were played.** The plan set one condition before any game:
on 200 held-out positions, the fine-tuned single agent (SA-LoRA) had to pick Stat's exact shot in at
least 35 % of them. It picked it in 19 %. The fine-tuned team (MA-LoRA) did worse than the untrained
team. As pre-registered, the run stopped there. The three-by-two win-rate table (3B prompted, 14B
prompted, 3B trained) therefore has no "3B trained" row.

## 1. Gate: agreement with Stat's choice on 200 held-out positions

Positions come from 30 new Stat-vs-Stat games (seeds 20270–20299), never used in training. Every
system decided through the same policy code as in games.

| System | Picks Stat's exact shot | 95 % Wilson CI | LLM calls per decision |
|---|---|---|---|
| Geometric rule (no LLM) | 16.5 % | [12.0, 22.3] | 0 |
| SA, base 3B | 15.0 % | [10.7, 20.6] | 1.01 |
| SA, base 3B through our conversion path (control) | 15.0 % | [10.7, 20.6] | 1.04 |
| **SA-LoRA** | **19.0 %** | [14.2, 25.0] | 1.00 |
| MA, base 3B | 16.0 % | [11.6, 21.7] | 3.94 |
| **MA-LoRA** | **9.0 %** | [5.8, 13.8] | 3.97 |
| Random pick (expected) | 12.5 % | | |

The control row matches the base model exactly, so our merge, convert and quantize path did not
change the model. Fallbacks were 0 to 0.5 % for every system.

**Each specialist against its own role label** (does its first pick equal the shot with the best
pot chance, the best position, the lowest risk; and how many of its top 3 are in the label's top 3):

| Specialist | First pick, base | First pick, LoRA | Top-3 overlap, base | Top-3 overlap, LoRA |
|---|---|---|---|---|
| Offense | 14.5 % | 33.5 % | 32.5 % | 55.7 % |
| Position | 10.0 % | 22.0 % | 32.8 % | 36.3 % |
| Risk | 23.5 % | 19.5 % | 35.8 % | 50.0 % |

The three specialists agreed on their first pick (so the coordinator was skipped) in 20 % of
positions with the base model and in 3 % with the LoRA models.

## 2. Training

One adapter per role, identical settings (LoRA rank 16 on all linear layers, 1 epoch, effective
batch 16, learning rate 1e-4, answer-only loss), on one NVIDIA L4. Training data: 4,000 positions
sampled from 6,649 unique positions on non-test seeds (the new Stat-vs-Stat games and earlier v2
logs; decisions by Stat 5,603, the geometric bot 739, SA 206, MA 101). No position from the test
seeds 9000–9029 or the gate seeds was used.

| Adapter | Examples | Steps | Minutes | Loss at step 10 → 50 → end |
|---|---|---|---|---|
| SA | 4,000 | 250 | 122.7 | 1.79 → 0.19 → 0.18 |
| Offense | 4,000 | 250 | 103.6 | 1.04 → 0.06 → 0.06 |
| Position | 4,000 | 250 | 106.9 | 0.99 → 0.09 → 0.09 |
| Risk | 4,000 | 250 | 109.8 | 0.98 → 0.06 → 0.06 |
| Coordinator | 2,942 | 184 | 112.4 | 2.27 → 0.01 → 0.01 |

Total 9.3 GPU-hours (SA 2.0; team 7.2). Loss is averaged over all answer tokens. Most of them are
fixed template text, so the loss falls fast and then stays flat; it does not show how often the
chosen shot is right.

## 3. Why the gate failed

**1. The v2 prompt does not contain what Stat decides on.** Stat ranks shots by simulated forecasts
(pot chance, scratch and foul chance, where the cue ball stops, the opponent's chances). The v2
prompt shows only a short description of each shot (ball, pocket, speed, spin, cut angle, an
easy/moderate/hard label) and the table layout. Fine-tuning cannot recover information the input
does not hold. To estimate how much of Stat's choice the descriptions predict, we fitted a simple
ranking model (conditional logit, 83 features parsed from the exact prompt text) on the same 4,000
training positions (`python experiments/ceiling_lora3b.py`). It agrees with Stat on 17.5 % of the
gate positions [12.9, 23.4] and 19.8 % of the training positions. SA-LoRA's 19 % is at that level.
The model does not use the ball coordinates, so it is an estimate, not a strict upper bound, but
SA-LoRA, which does see them, did no better. With the forecasts visible, Stat's choice would be a
fixed formula of them (100 % by construction). This is the information gap between the LLMs and Stat
that the v3 branch identified in the v2 design.

**2. "Exact shot" is a harsh target.** On the gate positions the second-best shot is within 0.05 of
the best shot's value (EV) in 118 of 200 positions, and exactly tied in 26, where Stat's choice is
decided only by shot id. The label analysis behind the plan (its section 1) worked with the
forecasts; the 35 % bar did not account for how little of the choice the prompt text reveals.

**3. The trained team broke down at the coordinator (likely).** The specialists did learn their
roles, mostly offense (first pick 14 → 34 %). But the coordinator was trained on perfect
nominations (the specialists' labels). In that data the right answer is the position specialist's
first pick 69 % of the time, so following it is a strong shortcut. In play, the trained specialists
agree with each other far less (3 % unanimous instead of 20 %), so the coordinator decides almost
every time, and the trained position specialist's first pick matches its own label only 22 % of the
time. The gate did not record per-position picks, so this explanation is not checked directly.

## Predictions vs outcome

1. **Gate: SA-LoRA agrees with Stat's exact shot in ≥ 35 % of gate positions. Failed** (19 %).
2. **Both trained systems win more than their prompted 3B versions. Not tested** (no games).
3. **Team effect within ±0.16 wins per seed. Not tested** (no games). At the gate the trained team
   agrees with Stat less than the trained single agent (9 % vs 19 %).

## What this means for the report

- Fine-tuning a 3B model on Stat's choices does not let it play like Stat when the prompt hides the
  forecasts Stat uses. The single agent learned about as much as the prompt text allows (19 %
  vs 17.5 % for a simple text-only model), a small gain over the untrained model (15 %).
- Training each role separately made the specialists better at their own roles but the team worse
  overall. A team trained one role at a time, with the coordinator trained on perfect inputs, does
  not add up to a better team. Training the coordinator on the trained specialists' real
  nominations would be the obvious fix; we did not run it.
- Together with the 14B result: neither a larger model nor role training gave the team an
  advantage over a single agent in v2. The comparison that can still show a trained-team effect is
  one where every player sees the forecasts (v3-B), which needs new labels and new training.

## Limitations

- One training run per adapter (one seed, one setting, one epoch); no tuning, by design.
- The gate measures exact agreement with Stat on single positions, not wins.
- The gate script saved only aggregate numbers, so there is no paired test of SA-LoRA against base
  SA and no value-based measure (such as EV regret) for the LLM systems.
- The text-only ranking model is one learner with hand-made features.

## Run notes

- One Google Cloud spot VM (`g2-standard-8`, 1 × L4, `us-central1-a`), project `cuemind-516017`,
  2026-11-28 16:44 UTC to 2026-11-29 04:58 UTC, no preemption. A smoke pass (6 games, 2 training
  steps, 20 gate positions, 4 games) ran first and stopped once on a script error in the conversion
  step (fixed in `60115fc`); the full run then ran without interruption.
- Data generation: 300 Stat-vs-Stat games (seeds 20000–20299, zero noise), 83 min on 8 workers.
- Serving: each adapter merged into the base model, converted to GGUF (llama.cpp b4100), quantized
  to Q4_K_M like the Ollama base model, served by Ollama with the base model's template.
- Code on the VM: commit `60115fc` (branch `lora-3b`); no changes during the full run.
- All cloud resources were deleted after the results were downloaded (VM, disk, NAT, router,
  firewall rule, scheduler job, service account, bucket, IAM bindings). Estimated cost about $6;
  exact billing appears about a day later.

## Files

- `results/lora_gate/gate.json`, `gate.txt`: gate results. `results/lora_gate_smoke/`: smoke pass.
- `results/lora_datagen/games.jsonl`: the 300 data-generation games; raw shot logs in
  `results/raw_logs_lora_datagen.zip`.
- `results/lora3b_artifacts/`: pipeline logs, progress, status, SFT manifest (with file hashes).
  Not in git (large, reproducible): the SFT files (`sft/`, 127 MB; rebuilt by
  `experiments/build_sft_data.py` from `raw_logs_v2.zip` and `raw_logs_lora_datagen.zip`) and the
  adapter weights (`adapters/`, 690 MB).
- `experiments/ceiling_lora3b.py`: the text-only ranking model of section 3.
