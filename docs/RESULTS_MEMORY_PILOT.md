# Game-memory pilot: results

Plan, measures and decision rule, written before any pilot game: [`PLAN_MEMORY_PILOT.md`](PLAN_MEMORY_PILOT.md).
Numbers: `results/pilot_memory/analysis.txt` (`python experiments/analyze_memory_pilot.py`).

**Outcome: game memory did not help, so by the decision rule it is reported as a negative result
and does not go into a main run.** The raw game log made the single agent worse, most of all late
in the game. The team with a game analyst was not better than the team without one.

**Setup.** Qwen 2.5 3B, v2 information (no forecasts in the prompt), against Stat, practice seeds
30000–30019, both seat orders, zero playing noise; 40 games per system, 160 in total, 0 errors.

## 1. Decision quality

EV regret: the value of Stat's best shot minus the value of the chosen shot, from the forecasts
stored with each menu. Lower is better; a random pick loses about 0.58.

| System | Decisions | EV regret | Late in the game (6th own decision on) | Picks Stat's best | Pot success | Scratches | Calls |
|---|---|---|---|---|---|---|---|
| SA, no memory | 250 | 0.381 | 0.455 | 15 % | 91 % | 5.6 % | 1.01 |
| SA, game memory | 255 | 0.470 | 0.754 | 11 % | 91 % | 2.4 % | 1.11 |
| MA, no memory (4 agents) | 266 | 0.390 | 0.475 | 16 % | 85 % | 7.5 % | 3.87 |
| MA, game analyst (5 agents) | 276 | 0.406 | 0.585 | 15 % | 92 % | 4.3 % | 4.74 |

Differences (a − b), 95 % bootstrap intervals over seeds:

| Comparison | EV regret | Late in the game | Wins per seed |
|---|---|---|---|
| Memory, single agent | **+0.089** [+0.006, +0.172] | **+0.299** [+0.121, +0.502] | −0.05 |
| Memory (analyst), team | +0.016 [−0.082, +0.111] | +0.110 [−0.141, +0.341] | −0.35 |
| Team − single, no memory | +0.009 [−0.066, +0.080] | +0.020 [−0.161, +0.225] | +0.15 |
| Team − single, with memory | −0.064 [−0.163, +0.040] | −0.169 [−0.401, +0.081] | −0.15 |

Late in the game the single agent with memory chose worse than a random pick from the same menus
(its regret was 1.08 times a random pick's; without memory 0.73), so the drop is not explained
by reaching harder positions.

## 2. Win rate against Stat (40 games each; direction only)

SA 9/40 (22 %) without memory, 8/40 (20 %) with. MA 12/40 (30 %) without memory, 5/40 (12 %)
with the analyst.

## 3. What the memory did

- **It changed behaviour in a sensible direction.** Scratches fell in both systems (SA 5.6 → 2.4 %,
  MA 7.5 → 4.3 %), and the team's pot success rose (85 → 92 %). The agents did take lessons from
  earlier mistakes.
- **But overall choices got worse.** The agents chose safer, lower-value shots more often, and the
  single agent lost track of the current table once the game log grew long (about 2,800 prompt
  tokens on average, more late in the game).
- **The analyst's briefings read well.** Example: "You are on the 8 ... You have missed with harder
  geometry and firm speed shots, so aim for easy geometry with softer speed and spin." The
  lessons are accurate, but they did not turn into better shot choices. Some briefings also named
  a specific shot although the analyst was told not to.

## Decision-rule outcome

- Memory helps the single agent: **no** (it hurts: +0.089, interval above zero).
- Memory helps the team: **no** (+0.016, interval includes zero).
- "The team adapts better": **not supported.** The team was hurt less than the single agent
  (−0.064 relative), but that difference is within noise, and the team with memory still did not
  beat the team without it.

## What this means for the report

For a 3B model, the bottleneck is judging each shot, not remembering the game. More context
(the game so far) does not substitute for the missing information about shots, and a long raw
log actively hurts a small model. Summarizing the history through a dedicated team member
softens the damage but does not turn memory into a gain.

## Limitations

- 20 seeds (40 games per system): win rates are direction only; decision-level measures carry
  the result.
- One memory format and one analyst prompt; no tuning.
- v2 information only; memory together with forecasts (v3-B) was not tested.

## Run notes

One on-demand `g2-standard-8` VM with an L4 (`us-central1-b`), 2026-11-29, code `e032d83` on
branch `game-memory`. Two restarts before the games: a unit test that depended on the course of
a game (fixed in `6b17a26`), and a crash when 8 workers opened the SQLite response cache at once
(fixed in `e032d83` with retries; the first smoke game is kept in
`results/pilot_mem_sa_mem_smoke`). The first SA decision after setup waited 117 s for the
model to load, so seconds are reported as medians. Raw logs: `results/raw_logs_pilot_memory.zip`.
