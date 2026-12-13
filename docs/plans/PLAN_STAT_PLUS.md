# Beating Stat: a stronger teacher for the fine-tuned agents (plan, branch `stat-plus`)

Written before any Stat+ result. Builds on `docs/RESULTS_V3.md` (v3-B: forecasts for everyone)
and `docs/plans/PLAN_LORA_V3B.md` (LoRA on v3-B prompts, labels = Stat's choice).

## 1. Why imitating Stat cannot beat Stat

In v3-B, Stat's choice is a fixed formula over numbers that are in the prompt: a rule using only
those numbers matches Stat 98.6% of the time (`PLAN_LORA_V3B.md` §2). A model fine-tuned to copy
Stat can at best become that formula, so it ties Stat (the fine-tuned SA's 54% is a tie within
its interval). Beating Stat requires labels from a player that is **better** than Stat.

## 2. Stat+ (the teacher), `src/cuemind/policies/stat_plus.py`

Same menu, same forecast noise model and same objective as Stat, plus three switchable upgrades:

| | Upgrade | Stat's weakness it targets |
|---|---|---|
| R | re-test Stat's top 4 shots with 12 more noisy strokes, pooled with the menu's 3 | 3 strokes are noisy; close calls go the wrong way |
| L | lookahead: value the follow-up position by test-shooting the best next pots (mine if I keep the turn, the opponent's if not) | "next shot" and "opponent's chance" are only geometric ease |
| A | weights by game situation: giving up the turn costs more when the opponent is close to finishing; on the 8 the leave does not matter | fixed weights all game |

Stat+ never sees the real stroke's noise; its extra strokes use the menu's noise preset (`low`).

## 3. Steps and go/no-go rules

1. **Teacher check (bots only, dev seeds 7000-7029, zero playing noise, seats swapped).**
   `statp_rla` (all upgrades) and `statp_r` (refine only) vs Stat, 60 games each.
   - **Go** if `statp_rla` wins ≥ 60% with the 95% CI above 50%.
   - If not, try ablations (`statp_rl`, `statp_ra`) and larger budgets once; if nothing passes,
     stop: the fallback conclusion is that imitation of a simulation player ties it.
   - Prediction (written now): refine alone gives 52-58%; all upgrades give 60-68%.
2. **Learnability check (no LLM).** Can Stat+'s choice be predicted from what the prompt shows
   (the 3-stroke forecasts and the game situation)? Fit a small scorer over per-shot prompt
   numbers plus situation features to Stat+'s labels; report agreement with Stat+ for Stat's formula
   and for the fitted scorer, then play the fitted scorer against Stat. This is the ceiling for
   any model reading the same prompt.
   - Prediction: Stat's formula agrees with Stat+ 50-65%; the fitted scorer adds 5-10 points.
3. **Labels.** Relabel the existing training positions (seeds 20000-20269, `results/raw_logs_lora_datagen.zip`)
   with Stat+: final choice for SA and the coordinator; per-role parts (offense, position, risk)
   from Stat+'s refined statistics.
4. **Training (GCP, the existing `gcp/` pipeline).** Same LoRA settings as `PLAN_LORA_V3B.md`.
   SA and MA get the same number of training examples in total.
5. **Evaluation.** Decision test on the held-out positions (seeds 20270-20299): agreement with
   Stat+ and value lost under Stat+'s scoring. Then games vs Stat, 60 seeds × 2 seats, zero
   playing noise: SA-tuned, MA-tuned, Stat+ (upper bound).

## 4. What would count as success

- MA-tuned beats Stat in games (win rate CI above 50%), and
- MA-tuned beats SA-tuned on the decision test (paired McNemar on agreement, bootstrap on value lost).

A tie between MA and SA with both above Stat would still show that LLM agents can learn a
stronger planner's skill, but not that the team adds value.
