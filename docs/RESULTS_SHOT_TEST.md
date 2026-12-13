# Stat+, learnability and the 3B shot-test tool: results

Plans and predictions: [`plans/PLAN_STAT_PLUS.md`](plans/PLAN_STAT_PLUS.md) and [`plans/PLAN_SHOT_TEST.md`](plans/PLAN_SHOT_TEST.md).
All games have zero playing noise, with each seed played from both seats. Win rates are against Stat,
with 95% Wilson intervals. The same tool with a 32B model is in [`RESULTS_SCALE_32B.md`](RESULTS_SCALE_32B.md).

## 1. Can a bot beat Stat on the same menu?

| Bot (no LLM) | What it adds to Stat | Seeds | Win rate |
|---|---|---|---|
| `statp_r` | more noisy test strokes | 7000-7029 | 50.0% [38, 62] |
| `statp_rla` | more strokes, lookahead, adaptive weights | 7000-7029 | 53.3% [41, 65] |
| `statp_big` | the same with a larger budget | 7000-7029 | 53.3% [41, 65] |
| **`statp_exact`** | one exact test stroke per shot, plus lookahead and adaptive weights | 7000-7029 | **66.7% [54, 77]** |
| `statp_exact`, later seeds | | 9000-9059, 10000-10099 | **68.1% [63, 73]** (320 games) |

More noisy simulation did not help. One test without noise did, because it matches how the games
are played. The four bots were compared on seeds 7000-7029, so the later seeds are the fair estimate.
By block, `statp_exact` won 51.7% (9000-9029), 70.0% (9030-9059) and 72.5% (10000-10099).

## 2. Could fine-tuning learn this?

We relabelled 3,816 training positions with `statp_exact`'s choice and fitted a small scorer to the
numbers the prompt shows (no LLM). On 733 held-out positions:

| Predictor | Agrees with `statp_exact` |
|---|---|
| Stat's own formula | 86.2% |
| Fitted scorer | 83.6% |

The scorer did not improve on Stat's formula. This suggests the deciding information is in the exact test,
not in the prompt, so we did not train LoRA adapters on these labels.

## 3. The shot-test tool with the 3B model

Seeds 9000-9029, 60 games per system.

| System | Win rate | Shots tested | Picks the best-tested shot |
|---|---|---|---|
| `sa_test` | 48.3% [36, 61] | 5.4 | 55.9% |
| `ma_test` | 45.0% [33, 58] | 4.8 | 51.8% |
| `statp_exact6` (no LLM, 6 tests) | 51.7% [39, 64] | up to 6 | always |

The 3B agents ignored the best test result in about half of their decisions.

## 4. Predictions against outcome

| Prediction | Outcome |
|---|---|
| More test strokes alone: 52-58% | Not met: 50.0% |
| All upgrades: 60-68% | Not met: 53.3% |
| Stat's formula agrees with Stat+ in 50-65% of positions; the fitted scorer adds 5-10 points | Not met: 86.2%, and the scorer was 2.6 points lower (tested on `statp_exact`) |
| `statp_exact6`: 60-68% | Not met on these seeds (51.7%); 60.0% over 9000-9059 |
| `sa_test` and `ma_test`: 58-66% | Not met: 48.3% and 45.0% |
| Small difference between MA and SA, with MA testing fewer shots | Met: −3.3 points, 4.8 against 5.4 shots |

## Reproduce

Configs: `statplus_check`, `statplus_check2`, `exact_100`, `shot_test`, `shot_test_ctrl`, `s32_ref`.
Learnability: `experiments/relabel_statplus.py`, then `experiments/learnability_statplus.py`.
Tool use: `python experiments/analyze_headline.py --tools`.
