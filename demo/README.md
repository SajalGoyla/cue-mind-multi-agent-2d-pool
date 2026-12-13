# CueMind demo — run-book

Two duels, about three minutes. Each one takes a single game, stops at a position
late in it that **both** players reached with the same balls on the table and the same
menu of legal shots, and shows what each of them did with it — and how differently the
game then ended.

```bash
streamlit run demo/app.py
```

No model, no GPU, no network, no physics engine. Every shot on screen is replayed
from the per-shot logs archived in `results/raw_logs_*.zip`, and the tables were drawn
ahead of time. Nothing can stall in front of an audience.

---

## Why one game is a controlled experiment

A seed fixes the rack, the break and the simulator's random streams, so two systems on
the same seed meet the same table and the same opponent and share the game until one of
them chooses differently. The demo stops at a position they **both** reached — not two
similar positions, the same one. The app asserts it rather than trusting it: identical
position hash, identical set of strokes offered.

It also never compares menu ids. The menu is shuffled before every decision so that
list order carries no information, which means `S07` labels a different stroke for
different systems. Everything is keyed on the physical shot — ball, pocket, speed,
spin. `tests/unit/test_demo_moments.py` pins all of this.

## The two duels, and why these two

Chosen by a published rule, not by eye:

```bash
PYTHONPATH=src python experiments/pick_demo_moment.py          # score every candidate
PYTHONPATH=src python experiments/pick_demo_moment.py --write  # write demo/demo_moments.json
```

A candidate is any position two paired systems both reached and answered differently,
where the single agent goes on to win and the team to lose — so the demo shows the
study's headline rather than an exception to it. The criteria, fixed before any score
was read, are a short ending, a late split, a menu worth choosing from, few balls left
on the table, and how plainly the moment shows *why* the team lost. A test asserts the
committed choice is still what the rule selects.

| | Fine-tuned 3B | 32B + shot-test tool |
|---|---|---|
| Candidates | 25 | 23 |
| Score of the winner | **0.917** | **0.759** |
| Shots left after the split | 5 | 5 |
| What differs | **the cue speed, and nothing else** | a different ball, a different pocket |

### Duel 1 — one word apart

They play the same game for thirteen shots. On the fourteenth both are on the stripes
with the 10, 11, 14 and 15 left, the reference player has already cleared the solids
and is sitting on the 8, and both are handed the same fifteen strokes — twelve pots
spread over four different balls, plus three safeties.

Both choose the same pot: the **15 into the bottom-right corner, with draw**. Identical
aim (`phi` 298.91 in both logs), identical spin (`b` -0.3 in both). The single agent
plays it at **medium**, the team at **soft** — cue speed 2.5 against 1.5.

**Both pot it.** Nothing separates the two clips until the balls stop rolling, which is
why the renderer rings the cue ball on the closing frame: 17 cm apart. From the single
agent's resting place the table runs out — 10, 11, 14, then the 8, four balls without
ever passing the turn. From the team's, the 14 is missed two shots later, the turn
passes, and the reference player pots the 8 it was already waiting on.

That is the study's error analysis in one picture: the right ball, the right pocket,
the wrong speed. Nothing about the *pot* was hard; the position was.

### Duel 2 — consensus overruling the measurement

Both sides hold the shot-test tool, and both use it: the single agent plays six shots
in the simulator before choosing, the team five. **The measurements agree** — the same
strokes score the same on both sides.

The single agent plays the best shot it measured (1.39) and runs the table out.
The team measured that same shot at 1.39, had tested two shots better than its own
pick, and played a 1.36 anyway — because every specialist had nominated it. It misses
two shots later and loses.

The team spent 4 model calls and 77 seconds to the single agent's 2 and 52.

## What step 2 draws

Each side's decision is one top-down pipeline, read like a flowchart:

```
the menu  ->  [ the model, or three specialists + a coordinator ]  ->  played
                         (+ the shot-test tool, in duel 2)
```

Every stage is a card, the gold pulse travels down the connector between them, and the
cards rise in sequence when the step comes into view. The colour of a card's left edge
says what it is: **mist** a list, **gold** a model call, **blue** the simulator tool,
**filled gold** the shot actually played. The quote under "played" is the system's own
rationale, with its internal shot ids swapped for the strokes they name - the models
answer in ids like `S13`, which mean nothing to anyone watching.

Under each pipeline sits a dashed blue box: **what Stat, the reference player, would
have played from the same menu**, and where the system's answer sits in Stat's ranking.
That number is computed with the experiment's own objective (`SearchWeights`, D-011),
not a retelling of it - a test replays it against every decision Stat actually made in
the archives and requires a perfect match, and a second test compares it candidate by
candidate with `cuemind.policies.search_bot`.

In both duels the single agent lands on **Stat's own first choice** and the team does
not. That is the sharpest line in the demo: the team is not choosing between good and
bad, it is talking itself out of the best shot on the table.

## The script

Captions are on screen, so the recording needs no voice-over and survives 2× playback.
Times are at 1×.

| | Time | What to do | What it says |
|---|---|---|---|
| **Open** | 0:00–0:15 | Tab 1, top of page | Code finds the legal shots and simulates them; the model only chooses. |
| **Step 1** | 0:15–0:45 | The position and the chips | Both players reached this identical table, both on the stripes. Fifteen legal strokes, already simulated — the model is never asked for an angle or a speed, only for an id. |
| **Step 2** | 0:45–1:10 | The two pipelines | Read them top down. One model call against four; three specialists nominate, a coordinator decides. The blue box under each is the reference player: **the single agent picked its first choice, the team its fourth.** |
| **Step 3** | 1:10–1:35 | The two GIFs, side by side | **Let them run twice.** Same aim, same spin, and *both pot the 15* — the only difference is the ringed cue ball, 17 cm apart. Say nothing; the picture is the argument. |
| **Step 4** | 1:35–1:55 | The two endings | From one resting place the table runs out, four balls. From the other the 14 is missed and the game is gone. |
| **Tab 2** | 1:50–2:10 | Steps 1 and 2 | Both hold the simulator tool. Both use it. The measurements agree. |
| | 2:10–2:35 | The bar charts | The single agent played the best thing it measured. The team had tested two better and took the consensus pick. |
| | 2:35–3:00 | Steps 3 and 4 | And it cost the game — at 4 calls and 77 seconds against 2 and 52. |
| **Close** | 3:00–3:20 | Terminal | `pytest -q` → 134 tests. One game shows the mechanism; the win rates come from 120 games per system. |

## Recording

1. Browser at 1920×1080. The tables size themselves to the viewport, so no zoom fiddling — but check step 3 shows both tables whole before you start recording.
2. Scroll slowly — the GIFs loop, so pausing on step 3 costs nothing and reads well.
3. Export at 1×, play at 1.5× or 2× in the room.

Keep the app open afterwards for questions.

## Rebuilding the pictures

```bash
PYTHONPATH=src python experiments/build_demo_media.py          # build what is missing
PYTHONPATH=src python experiments/build_demo_media.py --force  # rebuild everything
```

Ten pictures, about 11 MB, committed.

They are drawn **upright**, 560×1130, which is the orientation the experiment itself
uses — see *Orientation* below. An upright table is tall, so the app caps every picture
at 62% of the viewport height and each step shows a single row of tables: both stay
whole on whatever screen the talk is given from, without scrolling. Each clip then rests
on its closing frame for over a second, result stamped on it, so the table *after* the
shot is part of the animation rather than a separate picture. The builder replays each logged stroke and
**refuses to write a picture that disagrees with the log** — the study ran with zero
playing noise, so replay is exact rather than a re-enactment.

## If something misbehaves

| Symptom | What to do |
|---|---|
| A table is a yellow warning box | The pictures are missing. Run the builder above from the repository root. |
| A table is cut off | The cap is `76vh` in `src/cuemind/demo/theme.py`; lower it for a short window. |
| Everything is too big or too small | One knob: `html { font-size: 19px }` in `src/cuemind/demo/theme.py`. The page is in `rem` throughout. |
| `no raw_logs_*.zip archives` | Run from the repository root; the archives are committed under `results/`. |
| Anything else | The app needs no model and no network, so there is no live dependency to restart. |

## Files

| Path | What it is |
|---|---|
| `demo/app.py` | The demo. Two tabs, nothing else. |
| `demo/tab_duel.py` | One duel, in four steps. |
| `demo/media/` | The pre-rendered tables and GIFs. |
| `demo/demo_moments.json` | The chosen moments and their scores. Written by the picker; do not hand-edit. |
| `src/cuemind/demo/moments.py` | Loads a duel and re-checks every claim against the logs. |
| `src/cuemind/demo/render.py` | Draws tables and builds GIFs. The only part that needs the simulator. |
| `experiments/pick_demo_moment.py` | The selection rule. |
| `experiments/build_demo_media.py` | The picture builder. |
| `demo/explore_app.py` | The older developer app: live decisions, replays, the full fourteen-system ladder, results tables. Not used in the talk. |

## Orientation

The demo draws the table **upright**, because that is the frame the experiment is
defined in and the one the paper's figures use. pooltool's coordinates run `x` across
the short side (0–0.99 m, 4 diamonds) and `y` along the long side (0–1.98 m, 8
diamonds). Every pocket name comes from that frame — "top" means high `y`, "right"
means high `x` — and those names go straight into the prompts the models read
(`cuemind.candidates.describe`), as does every coordinate: *"Cue ball at (0.8, 2.6)
lower half"*, *"Pot 2 into the top-right corner"*. The models never see a picture at
all; the table is text to them.

Upright is therefore the **only** orientation in which the screen, the prompt and the
report agree. Turning the picture would turn the names with it, so a rationale quoted
verbatim saying "the top-right corner" would point somewhere else on screen.
`tests/unit/test_demo_render.py` checks all six pockets against the experiment's own
names, and pins the pictures as upright.

## Why the tables are drawn here rather than by pooltool

pooltool does the physics for every picture: the trajectories come from
`pooltool.simulate`, and the table geometry, pocket positions and ball radius are read
off pooltool's own table. Only the *drawing* is ours.

pooltool can render headlessly — `pooltool.image.image_stack` with the
`7_foot_overhead` camera works on a laptop and is fast (149 frames in about 3 s). It is
not used because its balls come out as **featureless white ellipses**: no number, no
colour, and stretched by the perspective camera. That was still true at 700×1400 with
the zoom camera. For a demo whose whole subject is *which ball into which pocket*, an
unlabelled ball is disqualifying.

The repo's other renderer, `cuemind.viz.table_plot`, draws the report's figures in
Plotly. It is readable, but it is built for a page — axis labels, wide margins, small
balls — and its static export needs kaleido, which conflicts with the pinned Plotly
version. `cuemind.demo.render` is therefore a small matplotlib drawer: numbered balls,
the deck's palette, a motion trail and a result stamp, rasterised straight to GIF.

## Colour

The app wears the deck's palette (`src/cuemind/demo/theme.py`): felt `#0F4D38`, cream
`#F4EEDD`, gold `#F2C12E`, with blue for the single agent and orange for the team —
the same pair as the slide and the report, so the demo and the paper cannot disagree
about which colour means what.

The test-value charts sit on cream and were checked with the dataviz validator. The
series pair passes every gate (all-pairs CVD ΔE 26.6 protan, 31.8 tritan; normal-vision
35.2). Two documented reliefs: orange is 2.48:1 against cream, under the 3:1 bar, so
every bar carries its value as a direct label; and the "measured but not played" bars
are a neutral grey, which trips the validator's chroma floor on purpose — that floor
exists to stop grey standing in for a *category*, and here it is not one.
