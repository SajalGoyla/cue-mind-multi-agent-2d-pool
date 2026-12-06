# Model-size results: Qwen2.5-32B (branch `stat-plus`)

Plan and predictions: `docs/PLAN_SCALE_32B.md` (written before any 32B game).
Setup: Qwen2.5-32B-Instruct (Ollama Q4_K_M) on one L4 spot VM on GCP, 2 games in parallel.
Seeds 9000-9059, both seats (120 games per system), zero playing noise. Same prompts, menus,
reference players and code as the 3B runs. 720 games, 0 errors; 37.7 h of VM time
(14 restarts after spot preemptions, all resumed). Results: `results/s32_shot_test`, `results/s32_v3a`,
`results/s32_v3b` (games; per-decision traces are kept locally, not in git; the GCP bucket was deleted),
pipeline logs in `results/s32_logs`. 95% Wilson CIs; MA−SA is paired by seed (bootstrap, 10,000 resamples).

## 1. Win rates

| # | Experiment | System | Opponent | Win rate [95% CI] |
|---|---|---|---|---|
| 1 | shot-test tool | **SA-test** | Stat | **62.5% [54, 71]** |
| 1 | shot-test tool | MA-test | Stat | 54.2% [45, 63] |
| ref | no LLM | Stat+ `exact` (all 15 shots tested) | Stat | ~61% (52% on 9000-29, 70% on 9030-59) |
| ref | no LLM | Stat+ `exact6` (6 shots tested) | Stat | ~60% (52%, 68%) |
| 2 | condition A (geometry + hints) | SA | Rule | 42.5% [34, 51] |
| 2 | condition A | MA | Rule | 47.5% [39, 56] |
| 3 | condition B (forecasts, no tool) | SA | Stat | 34.2% [26, 43] |
| 3 | condition B | MA | Stat | 41.7% [33, 51] |

MA − SA (paired by seed, percentage points): experiment 1 −8.3 [−18.3, +1.7];
experiment 2 +5.0 [−8.3, +18.3]; experiment 3 +7.5 [−5.0, +20.0]. None significant.

3B without the tool, zero-noise games only (`results/v3a_main`, `results/v3b_main`; seeds 9000-9029,
60 games per system): condition A 38.3% (SA) / 50.0% (MA) vs Rule; condition B 36.7% / 33.3% vs Stat.
32B on those same 30 seeds (60 games): A 43.3% / 43.3%; B 31.7% / 35.0%.

## 2. Decisions with the tool (experiment 1)

| Per decision | 3B SA-test | 3B MA-test | 32B SA-test | 32B MA-test |
|---|---|---|---|---|
| picks the best-tested shot | 56% | 52% | **92.8%** | 90.2% |
| Stat's top shot among those tested | 74% | 78% | 96.7% | 93.0% |
| value lost vs best tested | 0.064 | – | 0.003 | 0.005 |
| shots tested | 5.4 | – | 5.5 | 4.2 |
| same shot as Stat | – | – | 75.7% | 71.8% |

Without the tool (experiment 3) the 32B agents pick Stat's shot in 49% (SA) / 56% (MA) of decisions.

## 3. Predictions vs outcome

| Prediction | Outcome |
|---|---|
| 32B picks the best-tested shot in ≥ 80% of decisions | **Held**: 93% / 90% |
| Exp. 1: both above 3B, about 55-62%, close to `exact6`; beating Stat significantly not expected | SA-test 62.5% **beats Stat (CI above 50%)**, matching `exact`/`exact6`; MA-test 54% |
| MA vs SA within ±5 points in exp. 1 and 3 | Exp. 1 −8, exp. 3 +8: outside ±5 but not significant |
| Exp. 2: MA ≥ SA by 0-10 points | +5, not significant (3B without noise: +12, seeds 9000-9029) |

## 4. Conclusions

1. **Model size alone does not beat Stat.** Without the tool, the 32B SA loses clearly to
   Stat (34% [26, 43]) and MA does not beat it (42% [33, 51]): not clearly better than 3B in the same condition (37% / 33% without noise).
2. **Model size plus the shot-test tool does.** The tool is useless at 3B (48% / 45%) because the
   model ignores its results; at 32B the model reads them correctly 93% of the time and the single
   agent plays as well as the no-LLM Stat+ player (62.5% vs ~61%).
3. **The team adds no significant value at 32B** in any condition. MA leans ahead without the tool
   (+5, +8) and behind with it (−8: the specialists' nominations overlap, so MA tests fewer shots).

## 5. What is simulation worth? Rule vs Stat (added later)

Config `rule_vs_stat`: same 60 seeds, zero noise, 120 games. Each player has its own menu: Rule
(`rule_geo`) sees geometry and hints only, Stat its forecasts. No LLM.

| Player vs Stat | Information | Win rate [95% CI] | Minus Rule, paired by seed |
|---|---|---|---|
| Rule (no LLM) | geometry + hints | 30.8% [23, 40] | – |
| 32B SA | forecasts | 34.2% [26, 43] | +3.3 [−8, +15] |
| 32B MA | forecasts | 41.7% [33, 51] | +10.8 [−2, +23] |
| 32B MA-test | forecasts + shot tests | 54.2% [45, 63] | +23.3 [+13, +34] |
| 32B SA-test | forecasts + shot tests | 62.5% [54, 71] | +31.7 [+21, +43] |

Without simulation the formula player loses clearly to Stat. The 32B agents that read Stat's
forecasts are not significantly better than Rule, which has none. Rule and Stat also use different
formulas, so the gap is not purely the value of simulation.
