# What the games show: shot choice, fouls and how games unfold

Analysis of the 720 games from the fine-tuning run ([`RESULTS_LORA_V3B.md`](RESULTS_LORA_V3B.md)).
Numbers: `results/ft_v3b/game_analysis.txt` (`python experiments/analyze_games_ft_v3b.py`).
Figures: `results/figures/ft_v3b_*.png`.

**Data.** Six systems played Stat with zero playing noise, on seeds 9000–9059 in both seat
orders, 120 games each: 4,545 LLM decisions and 5,203 Stat decisions. Every logged decision
keeps its whole menu with the forecasts, so each choice can be valued exactly as Stat values
it (EV), whoever made it. "Lost value" (EV regret) is the EV of Stat's best shot minus the EV of
the chosen shot.

**Systems.**

| Label | What it is |
|---|---|
| SA, hidden | single agent, numbers hidden (v2 prompt) |
| SA, shown | single agent, numbers shown (v3-B prompt) |
| Team | the four-agent team, numbers shown |
| prompted / fine-tuned | untrained 3B model / LoRA-trained 3B model |

## Findings at a glance

1. **The prompted model usually picks the right pot but the wrong stroke.** Speed and spin
   account for half to two thirds of the value it loses.
2. **It reads the numbers correctly but weighs them badly.** It quotes them accurately, then
   picks a worse shot.
3. **Prompted agents prefer the second-listed shot, although the menu is shuffled.** With the
   numbers hidden, fine-tuning taught the model a shortcut instead: pick the first-listed shot.
4. **In the prompted team, the best shot is often nominated but passed over.** The coordinator
   is the weak link; after fine-tuning it is fixed.
5. **Fouls are not what separates the systems.** Every system fouls at about the same rate,
   and about half of all fouls happen on shots the forecast rated as safe.
6. **The fine-tuned model wins by running balls and finishing.** It pots more balls per turn,
   finishes the game more often, and cashes in Stat's turnovers as well as Stat cashes in its
   own.
7. **Same start, one different choice:** after the first different choice, the fine-tuned model
   wins 40 of the 56 games that only one of the two systems won. Between the fine-tuned team
   and the fine-tuned single agent, the choices are equally good and the win difference looks
   like chance.

## 1. Right pot, wrong stroke

![Where the lost value comes from](../results/figures/ft_v3b_lost_value.png)

We sorted every choice that differs from Stat's by the kind of difference.

| System | Lost value per decision | Right pot, other speed/spin | Other ball or pocket | Pot vs safety |
|---|---|---|---|---|
| SA, hidden, prompted | 0.417 | 0.209 (50 %) | 0.125 (30 %) | 0.083 (20 %) |
| SA, shown, prompted | 0.238 | 0.115 (48 %) | 0.071 (30 %) | 0.052 (22 %) |
| Team, prompted | 0.177 | 0.116 (65 %) | 0.048 (27 %) | 0.013 (7 %) |
| SA, shown, fine-tuned | 0.011 | 0.007 | 0.001 | 0.002 |

**How a wrong stroke costs value.** Take the prompted single agent with the numbers shown: in
39 % of its decisions it picks Stat's ball and pocket but a different speed or spin. Compared
with Stat's stroke for the same pot, its choice:

- pots less often: 75 % vs 86 %;
- leaves a harder next shot: ease 0.38 vs 0.54;
- risks a scratch: 2.8 % vs 0 %.

**What the prompted models prefer.**

- **Soft speed (the prompted single agents).** 49–54 % of their pots are soft, against Stat's
  44 %; firm speed 16–21 %, against 26 %.
- **More safeties (all prompted systems).** 21–24 % of their shots are safeties, against
  Stat's 17 %.
- **Weakest on the 8**, where the game is decided. The single agent with the numbers hidden
  loses 0.61 per decision there, its worst situation.

**What fine-tuning changed.** The fine-tuned model's stroke mix matches Stat's: soft 43 % and
firm 28 %, safeties 15 %. Its pots leave the same next-shot ease as Stat's (0.62).

**Why it matters.** Choosing the ball and pocket is easy geometry. Choosing speed and spin needs
a feel for where the cue ball goes. That is the physics an LLM cannot do on its own, and exactly
what the simulator's forecasts supply.

## 2. It reads the numbers but weighs them badly

The prompted single agent with the numbers shown quotes a percentage in 50 % of its reasons. In
93 % of those, the number is the chosen shot's real pot chance. Its reasons also cover the right
factors: position or next shot (84 %), scratch (69 %) and the opponent (87 %). The problem is the
trade-off. A typical logged case:

> "I choose the shot into the top-left corner with soft speed and stun. This shot has a 67% pot
> success rate and no scratch risk. The cue ball will end near the top rail, providing an easy
> next shot."

The same pot at the same soft speed, played with follow instead of stun, had a 100 % pot chance
and an equally easy next shot. So the reason is accurate, but the choice is worse: it gave up
0.66 of value. Fine-tuning replaces this with a compact ranking per
factor before the choice ("offense: ...; position: ...; risk: ...; best overall: S02").

## 3. List-order bias and a learned shortcut

![List-position bias](../results/figures/ft_v3b_list_position.png)

The menu is shuffled for every decision, and the prompt says "the list order means nothing".

| System | Picks the 1st-listed shot | Picks the 2nd-listed shot |
|---|---|---|
| Chance (given menu length) | 13–14 % | 11–12 % |
| SA, hidden, prompted | 11 % | **29 %** |
| SA, shown, prompted | 14 % | **25 %** |
| Team, prompted | 14 % | **35 %** |
| SA, hidden, fine-tuned | **54 %** | 15 % |
| SA, shown, fine-tuned | 16 % | 11 % |

- **Prompted models over-pick the second-listed shot** at about twice chance, also when it is
  not the best (21–32 %).
- **The fine-tuned model with the numbers hidden learned to pick the first-listed shot.** It
  could not see what decides Stat's choice, so it learned a weak pattern in the labels. In 11 %
  of positions two or more shots tie for the best value, and the label then goes to the lowest
  id.
- **With the numbers shown, the fine-tuned model has no list-order bias.** When the first- or
  second-listed shot is not the best, it picks it in only 1–2 % of cases.

This is a clean example of shortcut learning: training without the deciding information does
not fail silently, it learns something else.

## 4. The prompted team: the best shot is nominated, then passed over

| Team | Specialists unanimous | Stat's best nominated by someone | Chosen | Nominated but passed over |
|---|---|---|---|---|
| prompted | 44 % | 74 % | 29 % | **45 %** |
| fine-tuned | 29 % | **100 %** | 84 % | 15 % |

- **Prompted:** the specialists put Stat's best shot on the table three times out of four, but
  the coordinator chose it less than a third of the time.
- **Fine-tuned:** the best shot is always nominated. The coordinator follows the position
  specialist's first pick 79 % of the time. That is the closest single proxy for EV, because
  position value already includes the pot chance.
- **Interpretation:** this is where the team's division of labour breaks down without training.
  Each specialist does its part, but the coordinator cannot combine them.

## 5. Fouls

| System | Scratches per 100 shots | Wrong ball first | Stat in the same games |
|---|---|---|---|
| SA, hidden, prompted | 4.6 | 2.3 | 3.3 / 3.3 |
| SA, shown, prompted | 4.6 | 2.8 | 4.0 / 3.1 |
| SA, shown, fine-tuned | 3.4 | 2.5 | 3.8 / 2.2 |
| Team, fine-tuned | 3.5 | 3.1 | 4.0 / 2.6 |

- **All systems foul at about the same rate, Stat included.** In about half of all fouls (43–49 %
  for the systems with the numbers shown, 52 % for Stat), the forecast had said the shot was
  safe. Those fouls are mostly bad luck in the physics, not bad choices; three test strokes per
  shot cannot catch every scratch.
- **Where choices do differ: deliberately risky shots.** Prompted models pick a shot with a
  forecast foul chance above zero in 8–11 % of decisions. The fine-tuned model does so in 3.4 %,
  and Stat in 3.7 %.
- **Fouls are expensive.** After an LLM foul, Stat wins on its very next turn 43 % of the time:
  it has ball in hand. After an LLM safety, it does so 27 % of the time.

## 6. How games unfold

![Turns at the table](../results/figures/ft_v3b_turns.png)

A turn is a run of shots by one player until the table passes.

| System | Balls per turn | Turns that end the game with a win | Wins on its turn right after Stat hands over |
|---|---|---|---|
| SA, hidden, prompted | 1.9 [1.7, 2.1] | 9 % | 12 % [8, 16] |
| SA, shown, prompted | 2.1 [1.9, 2.4] | 13 % | 17 % [12, 23] |
| **SA, shown, fine-tuned** | **2.9 [2.6, 3.3]** | **27 %** | **33 % [27, 40]** |
| Team, fine-tuned | 2.6 [2.3, 2.9] | 19 % | 21 % [15, 28] |
| Stat (same games) | 2.65 | | 32 % |

- **Misses are rare; most turns end in a safety** (46–59 % of the LLM's turns). Pot success is
  87–95 % for every system. So a game is mostly about how often a player gets stuck with no good
  pot, and that depends on where the cue ball was left. That is the position play that fine-tuning
  fixed.
- **The fine-tuned model finishes games like Stat does.** It wins 61 of its 120 games by potting
  the 8 legally; the prompted model wins 31 that way. When Stat hands over the table, it wins on
  that very turn 33 % of the time, the same as Stat in the other direction (32 %).
- **The break does not decide the result.** The break is the same stroke for every system on a
  seed. The fine-tuned single agent wins 52 % when it breaks and 57 % when Stat breaks.

## 7. Same start, one different choice

![Paired seeds](../results/figures/ft_v3b_divergence.png)

**How the comparison works.** With zero playing noise, a seed plays out identically in two runs
until the first decision where the two LLMs choose differently. Stat never caused a split; we
checked every pair. So each pair of games is a controlled experiment: same position, one
different choice, then whatever follows.

| Pair (a vs b) | Identical games | First split at LLM decision (median) | b's choice is better at the split | Games only a won / only b won | Sign test |
|---|---|---|---|---|---|
| SA shown: prompted vs fine-tuned | 6 | 1st | 91 % | 16 / **40** | p = 0.002 |
| SA hidden vs shown, both fine-tuned | 8 | 1st | 94 % | 17 / **43** | p = 0.001 |
| SA hidden vs shown, both prompted | 7 | 1st | 59 % | 15 / 26 | p = 0.12 |
| Team: prompted vs fine-tuned | 8 | 1st | 92 % | 28 / 36 | p = 0.38 |
| Prompted: SA vs team | 9 | 1st | 54 % | 24 / 29 | p = 0.58 |
| Fine-tuned: SA vs team | **35** | 2nd | 45 % (equal value on average) | 25 / 14 | p = 0.11 |

- **Fine-tuning:** after the first different choice, the fine-tuned single agent goes on to win
  far more of the split games. That is the game-level effect of the better choices, measured
  position by position.
- **Team vs single agent, both fine-tuned:**
  - They play 35 of 120 games shot for shot identically.
  - Where they split, neither chose better on average (value gap −0.006).
  - Yet the single agent won 25 split games and the team 14.
  - So the team's lower win rate (45 % vs 54 %) comes from games decided after near-equal
    choices. It is what chance looks like in a chaotic game, not evidence that the team plays
    worse.
- **The team fine-tune converts less clearly than the single-agent one.** Its choices are better
  at the split in 92 % of games, but split games go 36 to 28. That matches the smaller win-rate
  gain for the team (+0.13 wins per seed, not significant).

## What this means for the presentation

- **Shot by shot, the LLM's weak spot is the physics part of the choice (speed and spin), not
  which ball to play.** The forecasts provide that part, and fine-tuning teaches the model to use
  it. This is the mechanism behind the 34 % → 54 % result.
- **Four LLM-specific failure modes, each with a number:**
  - list-order bias (the second-listed shot at twice chance);
  - shortcut learning when the information is missing (the first-listed shot, 54 %);
  - reasons that are accurate but don't match the choice (numbers quoted correctly, worse shot
    chosen);
  - a team coordinator that passes over its specialists' best nomination (45 %).
- **One different shot sends a game on a different path.** Single game outcomes are noisy.
  Decision-level measures and paired seeds are the reliable evidence, and they show no advantage
  for the team.

## Caveats

- **The yardstick is Stat's own.** Value is Stat's EV formula with three forecast strokes per
  shot. The fine-tuned models were trained toward that same formula, so their low regret is
  partly by construction. The game results are the independent check.
- **Text matching is crude.** Reasons were checked with simple text matching (the first
  percentage quoted, keyword mentions).
- **The p-values are not corrected for multiple comparisons.** The divergence counts are small,
  so read the weaker ones as direction only.
- **One setting.** Zero playing noise and one opponent.
