# Game-memory pilot: plan (written before any pilot game)

**Why.** The project asks whether a team of LLM agents makes better decisions over a whole game.
Yet in every run so far each agent saw only the current table and the last 3 shots, written as
"You: offense (S07), result: potted 4", where S07 refers to an old menu. No agent knew what it had
tried earlier in the game, why, or how it turned out, so the team had no way to adapt as the game
changed. This pilot gives the agents the game so far and measures whether that helps.

**What memory means here.**
- **Game log:** every turn of the game so far: the shot played (its full description), the team's
  own reason at the time (own turns only), and what happened (balls potted, fouls, whether the turn
  passed, where the cue ball stopped).
- **Single agent with memory:** reads the full game log instead of the last 3 shots. Still 1 call.
- **Team with memory:** a 5th member, the **game analyst**, reads the full game log and writes a
  briefing of at most 60 words (situation; what worked or failed in this game; one recommendation
  for this turn). The briefing is added to what the three specialists and the coordinator see.
  The team is otherwise unchanged, so it costs one extra call per decision.

Nothing else changes: Qwen 2.5 3B, prompts-v2 plus the memory blocks (`llm/prompts/memory/`), the
v2 information level (no forecasts in the prompt), the same menu and the same Stat.

**Design.** Four systems against Stat: SA and MA, each without and with memory. Practice seeds
30000–30019 (never used before), both seat orders, zero playing noise: 40 games per system, 160 in
total, on one L4 (about 2 hours, about $1).

**Measures.**
- Main: decision quality over all of a system's decisions (about 400–600 per system). EV regret is
  the value of Stat's best shot minus the value of the chosen shot, from the forecasts stored with
  every menu; also how often the system picks Stat's best shot.
- The same split by how far into the game the decision is (memory can only matter once there is
  something to remember).
- Pot success, scratches, safeties, win rate (40 games: direction only), calls, tokens and seconds.
- Comparisons use a bootstrap over seeds, so decisions from the same game stay together.

**Decision rule (fixed now).** Memory counts as helping a system if its mean EV regret falls by at
least 0.05 and the 95 % interval excludes zero. If it helps the single agent or the team, memory
goes into a main run on the test seeds (9000–9059). If it helps neither, the pilot is reported as
a negative result ("a 3B model does not use game memory") and the fine-tuning run
(`PLAN_LORA_V3B.md`) goes ahead without it. The team hypothesis ("the team adapts better") is
supported only if memory lowers the team's regret more than the single agent's.

**Expectation, stated honestly.** Stat wins with no memory and only one shot of look-ahead, so the
LLMs mainly lose on single-shot judgement. Memory can still help if the agents learn from what
happened earlier in the game; we expect small effects, if any.
