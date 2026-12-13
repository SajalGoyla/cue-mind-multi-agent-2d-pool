# Teaching the LLM to use the simulator's numbers (LoRA, Qwen 2.5 3B, v3-B): plan

Written before any training or game. Builds on [`RESULTS_LORA_3B.md`](../RESULTS_LORA_3B.md) (v2
fine-tuning, gate failed) and [`RESULTS_V3.md`](../RESULTS_V3.md) (condition B: forecasts for everyone).

## 1. The problem, in one paragraph

In v3-B every candidate shot in the prompt carries the simulator's numbers (pot, scratch and foul
chance, next-shot ease, the opponent's chance), the same numbers Stat uses. Even so, the prompted
3B agents pick Stat's best shot only about a quarter of the time and win 37 % (SA) and 33 % (MA)
against Stat at zero playing noise. The information is there; the model does not use it well.
That is a common weakness of LLM agents: they are handed good tool output and still weigh it
poorly. The fix we test is simple: fine-tune the model on a few thousand examples of the right
choice, so that it learns how to read the numbers.

## 2. Why this can work when the v2 fine-tuning did not

The v2 run trained the model to copy Stat's choice from prompts that **hid** the numbers Stat
decides on. From the model's point of view the labels looked like noise: similar-looking positions
had different answers for reasons it could not see. A simple model fitted to the v2 prompt text
reached only 17.5 % agreement, and the fine-tuned 3B reached 19 %.

In v3-B the deciding numbers are in the prompt. Checked on the logged v3-B games (zero noise):

| | Prompted SA | Prompted MA | Rule using only the numbers in the prompt |
|---|---|---|---|
| Picks Stat's best shot | 26 % | 29 % | **98.6 %** |
| Average value lost per shot (EV regret; random pick 0.58) | 0.25 | 0.18 | ~0 |

Same check on the v2 games (numbers hidden): SA 15 % and regret 0.41, MA 16 % and 0.41.

So in v3-B the right answer can be computed from the prompt, and the prompted model leaves most
of that on the table. This is a learnable target, unlike the v2 one.

## 3. Design

Everything is Qwen 2.5 3B, zero playing noise, against Stat, both seat orders. The **only**
differences between cells are what the prompt shows and whether the weights are fine-tuned.

**Main comparison (single agent, a 2 × 2):**

| | Prompted | Fine-tuned (LoRA) |
|---|---|---|
| Numbers hidden (v2 prompts) | SA-v2 | SA-v2-FT (the adapter already trained in the v2 run) |
| Numbers shown (v3-B prompts) | SA-v3B | **SA-v3B-FT (new)** |

Both fine-tuned adapters use the same 4,000 training positions and identical settings, so the two
fine-tuned cells differ only in the prompt.

**Team (research question 1):** MA-v3B (prompted) vs **MA-v3B-FT** (new): one adapter per role,
each trained on its own part of Stat's objective with the numbers visible, as in the v2 plan,
with one fix (below).

**What fine-tuning learns (labels).** Stat's choice is the shot with the highest expected value
(EV), computed from the forecasts. EV splits exactly into three parts:
pot chance + 0.5 × (pot chance × next-shot ease) − risk.

| Adapter | Learns to output |
|---|---|
| SA | the shot with the highest EV (Stat's choice) |
| Offense | top 3 by pot chance |
| Position | top 3 by pot chance × next-shot ease |
| Risk | top 3 by lowest risk (scratch, foul, opponent's chance) |
| Coordinator | the highest-EV shot among the shots its teammates actually nominated |

**The coordinator fix.** In the v2 run the coordinator was trained on *perfect* nominations and
learned a shortcut ("follow the position specialist") that failed with the real, imperfect
teammates. Here the coordinator is trained in a second step, on the nominations that the
**trained** specialists actually produce on the training positions.

**Training settings** (identical to the v2 run): LoRA rank 16 on all linear layers, 1 epoch,
4,000 examples per adapter, learning rate 1e-4, effective batch 16, answer-only loss. One change:
maximum length 4,608 tokens, because v3-B prompts are longer (coordinator prompts in the logged
v3-B games reach 4,474 tokens); training stops if more than 1 % of examples would be cut. The
coordinator gets at most 3,000 examples (positions where the trained specialists disagree), to
keep its training time close to the others'. Serving is unchanged: merge, convert to GGUF, Q4_K_M like the base model,
Ollama with the base model's template.

**Data.** Training positions: the same 4,000 non-test positions as the v2 run, with the prompts
rebuilt in the v3-B format (no new data games). A test checks the rebuilt prompts against the
prompts logged in Sajal's v3-B games, character for character, before training. Held-out
positions: all 398 positions from seeds 20270–20299, never trained on.

## 4. Measurements

**A. Decision quality on the 398 held-out positions** (fast, high statistical power), for every
system: how often it picks Stat's best shot, and its average EV regret. Paired tests between
systems on the same positions (McNemar for agreement, paired bootstrap for regret). Per-position
picks are saved this time.

**B. Games:** 120 games per system, seeds 9000–9059 (the usual 30 test seeds plus 30 new ones),
both seat orders, against Stat. Six systems: SA-v2, SA-v2-FT, SA-v3B, SA-v3B-FT, MA-v3B,
MA-v3B-FT (720 games). The prompted systems are re-run on the same machine so every comparison
uses the same hardware. Their earlier runs on seeds 9000–9029 serve as a reproducibility check.

**Metrics:** win rate against Stat (Wilson CI); paired per seed (bootstrap CI, sign test):
fine-tuned − prompted, v3B − v2, MA − SA; calls, tokens and seconds per decision; training
GPU-hours. The ceiling is 50 %: a perfect copy of Stat wins half its games against Stat.

**No performance gate this time.** The v2 run stopped on a performance bar and produced no game
results. Here the games are the measurement, so they are always played. The run stops only on a
technical failure: our conversion of the untouched base model must not agree with Stat
differently from the base model on the held-out positions (paired McNemar test, p ≥ 0.01), and
every system must have at most 5 % fallbacks.

## 5. Predictions (stated before training)

1. **Decision quality:** SA-v3B-FT picks Stat's best shot in at least 50 % of held-out positions
   (prompted: about 26 %) and at least halves the EV regret.
2. **Games:** SA-v3B-FT wins more often against Stat than SA-v3B; point estimate at least 45 %
   (SA-v3B: 37 % on seeds 9000–9029).
3. **Information is what makes training work:** SA-v2-FT stays close to SA-v2: agreement at most
   22 %, regret at least 0.30, win rate within ±10 points.
4. **Team:** MA-v3B-FT − SA-v3B-FT stays within ±0.16 wins per seed, at about 4× the cost per
   decision.

## 6. How the result will read (whatever it is)

One table carries the story: the 2 × 2 above with win rate and decision quality in each cell,
plus the two MA rows. Possible readings:
- Fine-tuning helps only when the numbers are in the prompt: **the model needs the information
  and the training to use it.**
- If SA-v3B-FT is still far from Stat, a cheap fine-tune is not enough to make a 3B model use
  numeric tool output well, which is also worth reporting.
- MA-FT vs SA-FT answers the team question under the conditions most favourable to the team
  (every agent informed and trained).

## 7. Limitations (known now)

- Fine-tuning copies Stat, so it cannot beat Stat; the question is how much of the gap a small,
  cheap fine-tune closes.
- Training positions come from Stat's games; in play, the fine-tuned model reaches its own
  positions (a mild distribution shift).
- One training run per adapter, no tuning.
- Zero playing noise only. At low noise the prompted v3-B agents already play about as well as
  Stat (48 % and 53 %), so there is little to gain.

## 8. Running it (one launch on GCP, same setup as before)

One spot `g2-standard-8` VM with an L4, resumable stages, results to a bucket, VM shuts itself
down, then everything is deleted. A smoke pass runs first.

| Stage | Work | Time (estimate) |
|---|---|---|
| 0 | Setup; smoke pass | 1 h |
| 1 | Build v3-B training data; prompt check against logged v3-B prompts | 10 min |
| 2 | Train SA-v3B-FT | 3 h |
| 3 | Convert SA-v3B-FT and SA-v2-FT; decision quality for the SA systems | 1 h |
| 4 | Games: SA-v2, SA-v2-FT, SA-v3B, SA-v3B-FT (480 games). **SA results complete** | 2.5 h |
| 5 | Train offense, position and risk adapters | 9 h |
| 6 | Trained specialists nominate on the training positions; build and train the coordinator | 5 h |
| 7 | Convert; decision quality for the MA systems; games MA-v3B, MA-v3B-FT (240 games) | 3.5 h |
| 8 | Analysis, upload, shutdown | 10 min |

About 25 hours in total; the single-agent results (the main 2 × 2) are complete after about 8.
Estimated cost about $10 on a spot VM (about $22 if only an on-demand VM is available); cap $30.

## 9. Code changes (new branch `lora-v3b`, from `v3-games` plus the `lora-3b` training code)

1. Training data builder: `--info forecasts` renders v3-B prompts; prompt check against
   `raw_logs_v3.zip`; maximum length 4,096.
2. Coordinator data from real nominations: run the trained specialists on the training
   positions, then label the highest-EV shot among their nominations.
3. Decision-quality evaluation (replaces the gate): per-position picks, agreement, EV regret,
   paired tests, technical checks only.
4. Game configs for the six systems; analysis script for the 2 × 2 and MA rows.
5. `gcp/pipeline.sh` stages as in section 8; the v2-FT adapter is uploaded from the earlier run.
