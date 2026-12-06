# CueMind demo — run-book

A 3½-minute demo that takes **one seed** and shows what every system in the study did
with it. Play it at 1.5× or 2× in the talk (≈1m45s at 2×) to leave room for the slides
and questions.

```bash
streamlit run demo/app.py        # the whole demo is the first tab
```

Nothing here needs a model, a GPU or a network: the first tab replays the per-shot
traces archived in `results/raw_logs_*.zip`. That is also the fallback if the live
model misbehaves during the talk.

---

## Why one seed is a controlled experiment

A seed fixes the rack, the break and the simulator's random streams (common random
numbers, D-016). Every system therefore meets an identical table and an identical
opponent, and they share the opening of the game until one of them chooses
differently. **At that first decision all fourteen are looking at the same position and
the same menu** — which is the demo's centrepiece.

Two things the app checks rather than assumes, because getting either wrong would put a
lie on screen:

- **Menu ids are not comparable.** The menu is shuffled before every decision so that
  list order carries no information (D-019). On the demo seed, *11 of the 12 ids label
  more than one stroke* across systems. Everything is therefore keyed on the physical
  shot — ball, pocket, speed, spin — and each system's `S07` is shown only as its own
  local label. `tests/unit/test_demo_compare.py` pins this.
- **Information regimes differ by design.** The screen reports how many systems were
  offered exactly the same strokes. On the demo seed that is 13 of 14; Rule is the
  exception and gets a geometric menu, because it never sees a simulation.

## The seed was chosen by a rule, not by eye

```bash
python experiments/pick_demo_seed.py            # score all 60 seed/seat combinations
python experiments/pick_demo_seed.py --write    # write demo/demo_seed.json
```

Criteria, fixed before the scores were looked at: full coverage of all fourteen
systems, menu agreement, how well results follow the ladder, how many genuinely
different strokes appear, a bonus when every system picks the same ball and pocket, and
brevity. Top of the ranking:

```
  9025  system 14/14  menu 1.00  ladder 0.54  split 0.83 (5 strokes)  ball 1  brev 0.64  ->  0.805
  9027  stat   14/14  menu 1.00  ladder 0.77  split 1.00 (7 strokes)  ball 0  brev 0.64  ->  0.775
  9002  system 14/14  menu 1.00  ladder 0.83  split 1.00 (6 strokes)  ball 0  brev 0.43  ->  0.764
  9017  stat   14/14  menu 1.00  ladder 0.77  split 0.67 (4 strokes)  ball 1  brev 0.14  ->  0.764
  9026  system 14/14  menu 1.00  ladder 0.71  split 1.00 (8 strokes)  ball 0  brev 0.64  ->  0.761
```

**Seed 9025, the system breaks.** A test asserts that the committed
`demo/demo_seed.json` is still what the scoring selects, so the choice cannot quietly
drift. Any seed from 9000 to 9029 can be typed into the sidebar instead.

---

## The script

Captions only — no voice-over, so the demo survives 2× playback. Times are at 1×.

### Act 0 · 0:00–0:20 · The table

Open the app on the first tab. The caption at the top already states the setup: seed
9025 fixes the rack, the break and the random streams, so all fourteen systems meet an
identical table.

> **Caption:** One seed. One table. Fourteen systems, from a geometry formula to a
> fine-tuned model to a 32B agent with a simulator tool.

### Act 1 · 0:20–1:05 · Step 1 — the menu

The position and the menu of legal shots with the simulator's numbers. Read one row
aloud, as on the "how it works" slide.

> **Caption:** Code enumerates every legal shot and simulates it. The model is never
> asked for an angle or a speed — only to pick a row.
>
> **Caption:** Checked, not assumed: 13 of 14 systems were handed exactly these
> strokes. Rule gets a geometric menu — it never sees a simulation.

### Act 2 · 1:05–2:00 · Step 2 — the answers

One card per genuinely different stroke, with the systems that chose it, then the
reasoning in each system's own words, the shot-test tool's six tests, and the team's
specialist nominations.

> **Caption:** Same position, same menu — **five different answers**. Every one of them
> picks the 10 into the top-right corner. They differ only in speed and spin.
>
> **Caption:** That is the error analysis in one screen: the right ball, the wrong
> stroke. Speed and spin are 48–65% of the value the prompted model loses.
>
> **Caption:** The 32B agent tested six shots and played the best-tested one. The 3B
> agent had the same six results and played something else — 56% against 93%.

### Act 3 · 2:00–2:40 · Step 3 — where it led

The fan-out chart and the per-system table, then the later shared positions.

> **Caption:** From that one decision, 6 of 14 went on to beat the reference player on
> this table. The fine-tuned pair both won — the single agent on 9 model calls, the
> team on 34 for the same result.
>
> **Caption:** One seed illustrates; it does not prove. The win rates come from 120
> games per system.

### Act 4 · 2:40–3:05 · From one seed to 4,112 games

Switch to the **Results** tab (or run the two scripts live).

```bash
python experiments/analyze_headline.py     # results/headline.md + the win-rate figure
python experiments/make_report_figures.py  # the report's figure + every quoted number
```

> **Caption:** Every number in the report is recomputed from the game logs by that
> script. The report cannot drift from the data.

### Act 5 · 3:05–3:30 · The code

Split the screen with a terminal.

```bash
pytest -q                                   # 103 tests
pytest tests/unit/test_robustness.py -q     # retry, give-up, degenerate geometry
pytest tests/unit/test_demo_compare.py -q   # the demo's own guarantees
```

> **Caption:** 103 tests. The simulator retries a failed stroke with a nudge, gives up
> loudly rather than silently, and counts a failed rollout as a foul.
>
> **Caption:** Outputs are schema-constrained with one corrective retry, then a
> fallback rule. On this seed the fallback fired 0 times in 82 decisions.
>
> **Caption:** The archives are read in place — 4,086 game logs, nothing extracted, an
> 8 ms index. The demo tests run with nothing installed but pytest, which is what CI
> does.

---

## Recording

Record a 1080p screen capture of the run above and keep it beside the app:

1. Set the browser to 1920×1080 and zoom so Act 2's cards fit on one screen.
2. Walk the script without pausing; the app is instant, so there is nothing to wait for.
3. Export at 1×. Play at 1.5× or 2× in the room.

Play the recording in the talk, and keep the app open for questions — the sidebar's
seed box answers "what about a different table?" live.

## If something misbehaves

| Symptom | What to do |
|---|---|
| A tab errors | The first tab needs no model. Stay on it. |
| "no raw_logs_*.zip archives" | Run from the repository root; the archives are committed under `results/`. |
| The live tabs are slow | They compile the physics kernels on first use. The first tab does not. |
| Ollama is not running | Only the "Decide a shot" tab needs it; use Offline (fake LLM). |

## Files

| Path | What it is |
|---|---|
| `demo/app.py` | The Streamlit app; four tabs. |
| `demo/tab_compare.py` | The comparison view — slide 18's three steps. |
| `demo/demo_seed.json` | The chosen seed and its score. Written by the picker; do not hand-edit. |
| `src/cuemind/demo/` | Archive reading, seed comparison, the deck's theme. |
| `experiments/pick_demo_seed.py` | The seed-scoring rule. |

## Colour

The app wears the deck's palette (`src/cuemind/demo/theme.py`): felt `#0F4D38`, cream
`#F4EEDD`, gold `#F2C12E`. Charts sit on cream panels and reuse the report's series
colours so the demo and the paper cannot disagree about which colour means what. The
pair was checked with the dataviz validator against the cream surface — all-pairs CVD
ΔE 26.6 (protan), 31.8 (tritan), normal-vision 35.2 — with one documented relief:
orange is 2.48:1 against cream, under the 3:1 bar, so every chart carries direct
labels. The no-LLM series is deliberately a neutral rather than a third categorical
hue, and always ships with its own marker shape and a written result.
