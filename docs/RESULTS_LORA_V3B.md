# Teaching the LLM to use the simulator's numbers (LoRA, Qwen 2.5 3B, v3-B): results

Plan, predictions and technical checks, written before any training or game:
[`PLAN_LORA_V3B.md`](PLAN_LORA_V3B.md). Numbers: `results/ft_v3b/analysis.txt`
(`python experiments/analyze_ft_v3b.py`), `results/ft_eval_sa/eval.txt`, `results/ft_eval_ma/eval.txt`.

**Outcome.**
- **Fine-tuning works when the simulator's numbers are in the prompt.** The fine-tuned single agent
  picks Stat's best shot in 83 % of held-out positions (prompted: 26 %). It wins 54 % of its games
  against Stat (prompted: 34 %), which is level with Stat.
- **With the numbers hidden, the same training barely changes anything.**
- **The fine-tuned team is not better than the fine-tuned single agent.** Its decisions are as
  good, it won fewer games (45 % vs 54 %, within noise), and it needs about 4 times the calls.

**Setup.**
- Model: Qwen 2.5 3B. Either prompted, or LoRA fine-tuned as in the plan: rank 16, 1 epoch,
  4,000 training positions, answer-only loss.
- Games: against Stat, zero playing noise, seeds 9000–9059, both seat orders. 120 games per
  system, 720 in total, 0 errors.
- Decision test: all 398 positions from seeds 20270–20299, none of them trained on.
- The prompts are the frozen v2 prompts (numbers hidden) and the frozen v3-B prompts (numbers
  shown). The only differences between systems are the prompt and the weights.

## 1. Main table

Decision quality is measured on the 398 held-out positions. EV regret is the value of Stat's best
shot minus the value of the chosen shot; lower is better, and a random pick loses about 0.58.
Wins are against Stat over 120 games, with a 95 % Wilson interval. A perfect copy of Stat wins
50 %. Calls and seconds are per decision in the games.

| System | Picks Stat's best | EV regret | Wins vs Stat | Calls | Seconds |
|---|---|---|---|---|---|
| Geometric rule (no LLM) | 16.6 % | 0.411 | | 0 | |
| Rule on the printed numbers (no LLM) | 98.0 % | 0.000 | | 0 | |
| SA, numbers hidden, prompted | 18.1 % | 0.446 | 25.0 % [18.1, 33.4] | 1.02 | 1.8 |
| SA, numbers hidden, fine-tuned | 19.8 % | 0.398 | 32.5 % [24.8, 41.3] | 1.00 | 1.0 |
| SA, numbers shown, prompted | 25.9 % | 0.277 | 34.2 % [26.3, 43.0] | 1.01 | 2.1 |
| **SA, numbers shown, fine-tuned** | **83.2 %** | **0.011** | **54.2 % [45.3, 62.8]** | 1.00 | 1.4 |
| MA, numbers shown, prompted | 25.4 % | 0.176 | 38.3 % [30.1, 47.3] | 3.66 | 16.4 |
| MA, numbers shown, fine-tuned | 84.4 % | 0.009 | 45.0 % [36.4, 53.9] | 3.71 | 9.4 |

## 2. Paired comparisons

The decision test is paired on the same 398 positions: McNemar for picking Stat's best, and a
paired bootstrap for regret. Games are paired by seed (two games per seed, one in each seat
order): mean difference in wins per seed, with a bootstrap 95 % interval and a sign test.

| Comparison (a − b) | Picks Stat's best | EV regret | Wins per seed |
|---|---|---|---|
| Fine-tuning, numbers shown (SA) | **+57.3 pts**, p < 0.0001 | **−0.266** [−0.313, −0.222] | **+0.400** [+0.167, +0.650], p = 0.017 |
| Fine-tuning, numbers hidden (SA) | +1.8 pts, p = 0.49 | −0.048 [−0.106, +0.012] | +0.150 [−0.050, +0.350], p = 0.25 |
| Showing the numbers, prompted SA | +7.8 pts, p = 0.001 | −0.169 [−0.230, −0.110] | +0.183 [−0.033, +0.400], p = 0.16 |
| Showing the numbers, fine-tuned SA | **+63.3 pts**, p < 0.0001 | **−0.388** [−0.446, −0.334] | **+0.433** [+0.217, +0.650], p = 0.003 |
| Fine-tuning, numbers shown (MA) | **+59.0 pts**, p < 0.0001 | **−0.166** [−0.200, −0.136] | +0.133 [−0.133, +0.383], p = 0.43 |
| Team − single agent, prompted | −0.5 pts, p = 0.90 | **−0.101** [−0.145, −0.060] | +0.083 [−0.133, +0.300], p = 0.38 |
| Team − single agent, fine-tuned | +1.3 pts, p = 0.63 | −0.001 [−0.008, +0.005] | −0.183 [−0.400, +0.017], p = 0.15 |

The interaction (fine-tuning gain with the numbers shown minus the gain with them hidden) is
+0.250 wins per seed [−0.033, +0.533].

## 3. Predictions against outcome

| Prediction (written before training) | Outcome | |
|---|---|---|
| 1. SA-v3B-FT picks Stat's best in ≥ 50 % and at least halves EV regret | 83.2 %; regret 0.277 → 0.011 | met |
| 2. SA-v3B-FT wins more than SA-v3B, point estimate ≥ 45 % | 54.2 % vs 34.2 %; +0.40 wins per seed | met |
| 3. SA-v2-FT stays close to SA-v2: ≤ 22 %, regret ≥ 0.30, win rate within ±10 points | 19.8 %, 0.398, +7.5 points | met |
| 4. MA-v3B-FT − SA-v3B-FT within ±0.16 wins per seed, at about 4× the cost | −0.183 [−0.400, +0.017]; 3.7× calls, 3.7× input tokens, 6.7× seconds | not met, narrowly: the team did slightly worse, within noise |

## 4. What this means

- **The model needs the information, and it needs training to use it.** When the simulator's
  numbers are in the prompt, the prompted 3B model still picks Stat's best shot only a quarter of
  the time. A small fine-tune (3 GPU-hours on one L4) teaches it to read the numbers. It then
  picks Stat's best in 83 % of positions, and its other picks are near-ties (mean regret 0.011).
  In games it plays level with Stat. Without the numbers, the same training does little, as in
  [`RESULTS_LORA_3B.md`](RESULTS_LORA_3B.md): the limit there was the missing information, not
  the model.
- **RQ2 (tool vs agents).** The simulation output is what matters, and training is what unlocks
  it. Showing the numbers to the fine-tuned model is worth +0.43 wins per seed. Adding agents to
  the fine-tuned model is worth −0.18.
- **RQ1 (team vs single agent).** The test was set up as favourably for the team as we could:
  every agent sees the numbers and every agent is trained. Even so, the team decides exactly as
  well as the single agent (84 % vs 83 %, regret 0.009 vs 0.011), and it does not win more games.
  It costs about 4 times the calls and 7 times the seconds.
  - Prompted, the team gives up less value per decision than the single agent (regret 0.176 vs
    0.277), without picking Stat's best more often.
  - That edge did not turn into significantly more wins: 38 % vs 34 %, +0.08 wins per seed,
    p = 0.38.
- **The team fix worked.** The fine-tuned specialists learned their roles. Each one's first pick
  matches its label in 100 % (offense), 88 % (position) and 94 % (safety) of held-out positions,
  against 43 %, 29 % and 42 % when prompted. Stat's best shot was always among the nominations
  (prompted: 74 %). The coordinator, trained on these real nominations, picks Stat's best in 84 %
  of positions. In the earlier v2 run it was trained on perfect nominations, and the team reached
  only 9 %.
- **Fine-tuning also made the model cheaper to run.** Answers got shorter (64 vs 107 output
  tokens) and decisions got faster (SA 1.4 vs 2.1 s, MA 9.4 vs 16.4 s).

## 5. Limitations

- **Fine-tuning copies Stat, so it cannot beat Stat.** 54 % means level with Stat: the interval
  includes 50 %. A fixed rule on the same printed numbers matches Stat 98 % of the time. The point
  is that a small LLM handed tool output does not use it well until it is trained to. The point is
  not that an LLM is needed to apply the formula.
- **The team's games and decisions disagree, and we cannot explain why.** On the held-out
  positions the fine-tuned team and single agent decide alike, yet in games the team won
  9 points less. The difference is within noise.
- **Small samples, one setting.** 120 games per system, so win-rate intervals are about
  ±9 points. Zero playing noise only. One training run per adapter, with no tuning.
- **Mild distribution shift.** The training positions come from Stat's games, while in play the
  fine-tuned model reaches its own positions.
- **Reproducibility of the prompted systems.** On seeds 9000–9029 the reruns matched the earlier
  runs for the single agent: 12 vs 13 wins of 60 with the numbers hidden, and 21 vs 22 with them
  shown. The prompted team won 25 of 60 against 20 of 60 earlier, which is within noise.

## Run notes

- **Machine and timing.** One on-demand `g2-standard-8` VM with an L4 GPU in `us-central1-b`. It
  ran from 2026-11-29 19:40 to 2026-11-30 18:25 UTC, about 22.75 hours including a 50-minute
  smoke pass.
- **Code.** Commit `d9ec69d` on branch `game-memory`: the `lora-v3b` code plus the SQLite cache
  fix for 8 workers. Game memory was off.
- **Training.** 14.4 GPU-hours in total: 3.0 for the single agent and 11.4 for the four team
  adapters. The coordinator was trained on 2,950 examples, from the training positions where
  the trained specialists disagreed (they were unanimous in 26 %).
- **Technical checks passed.** Our conversion of the untouched base model agrees with the base
  model: 25.6 % vs 25.9 %, McNemar p = 1.0. Fallbacks were at most 0.5 %.
- **Cost.** About $20, an estimate from VM hours; the billing page has the exact figure.
- **Files.** Raw logs: `results/raw_logs_ft_v3b.zip`. Stage logs:
  `results/ft_v3b_artifacts/logs/`. Adapters (685 MB) and training data (222 MB) are kept
  locally under `results/ft_v3b_artifacts/` and are git-ignored.
