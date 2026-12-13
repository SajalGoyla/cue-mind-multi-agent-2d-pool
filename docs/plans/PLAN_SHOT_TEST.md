# Shot tests: giving SA and MA the tool that makes Stat+ better (plan, branch `stat-plus`)

Written before the shot-test games finished. Follows `docs/plans/PLAN_STAT_PLUS.md`.

## 1. What the Stat+ work showed

| Check | Result |
|---|---|
| Stat+ round 1 (`statp_rla`, `statp_r`: more noisy test strokes, lookahead, adaptive weights) | 53%, 50% vs Stat: fail |
| Stat+ round 2 `statp_big` (2.5x the budget, same noise mismatch) | 53% [41, 65]: fail |
| Stat+ round 2 `statp_exact` (every menu shot test-played once at the playing noise, zero) | **67% [54, 77]**, p = 0.02: pass |
| Where `exact`'s choice sits in Stat's ranking (3,816 training positions relabelled) | same as Stat 86%; Stat's #2 in 10.6%, top 3 in 99.0%, top 6 in 99.8% |
| Learnability: a scorer over the prompt's numbers + game situation, fitted to `exact`'s labels | 83.6% agreement on held-out games, below Stat's own formula (86.2%); also below it on the training games |

Reading:
- What beats Stat is a reliable test of the top few shots, not more knowledge or better weights.
- The information that decides those close calls is not in the prompt. A model fine-tuned on `exact`'s
  labels can at best become Stat's formula again, so LoRA on these labels would tie Stat; we do not
  spend GCP credits on it.

## 2. The shot-test tool

`stat_plus.run_shot_test` plays one shot once on a copy of the table and scores it exactly like
`statp_exact` (same lookahead and situation weights, pooled with the menu forecast). The agents see
one line per tested shot: called ball potted or not, foul, who shoots next, whether the next pot
is makeable, where the cue ball stops, and the test value.

| System | Steps | LLM calls | Tests |
|---|---|---|---|
| `sa_test` | one call shortlists 6 shots → tests → second call picks one tested shot | 2 | 6 |
| `ma_test` | offense, position, risk nominate 3 each → up to 6 of the union tested (round-robin by rank) → coordinator picks one tested shot (no unanimity shortcut) | 4 | ≤ 6 |
| `statp_exact6` | no LLM: Stat's top 6 tested, highest value chosen | 0 | 6 |

Same budget for SA and MA. If the union of MA's nominations has fewer than 6 shots, MA tests fewer (conservative
for MA). If the final answer is unusable after one retry, the system takes the best-tested shot.
Prompts: `llm/prompts/tools/` (hashed separately as `tools_prompt_version`; the v2/v3 prompt hash is unchanged).

## 3. Experiment `experiments/configs/shot_test.yaml`

v3-B information (forecasts for everyone), test seeds 9000-9029, both seats, zero playing noise,
60 games each vs Stat: `statp_exact6`, `sa_test`, `ma_test`. qwen2.5:3b-instruct, local Ollama.

Predictions (written before the results):
- `statp_exact6` ≈ `statp_exact`: 60-68%.
- `sa_test` and `ma_test`: both above Stat (58-66%), since any sensible 6-shot shortlist covers
  Stat's top 3 and the tests make the final choice easy.
- MA vs SA: small difference. MA's shortlists overlap (the three specialists often nominate the
  same pot at different speeds), so MA often tests fewer than 6 shots; SA tests 6.

Per-decision measures from the traces: shots tested, whether the chosen shot has the highest
test value among those tested, and (after relabelling the game positions with `statp_exact`) whether
the tested set contains `exact`'s choice.

## 4. What would count as success

- `ma_test` beats Stat (win-rate CI above 50%): the team with the tool beats the simulation player.
- `ma_test` vs `sa_test`: MA better on coverage of `exact`'s choice and on win rate. A tie would mean
  the tool, not the team, is what matters.
