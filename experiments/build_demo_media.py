"""Pre-render every picture the demo shows, so the talk's app needs no physics.

    PYTHONPATH=src python experiments/build_demo_media.py          # build what is missing
    PYTHONPATH=src python experiments/build_demo_media.py --force  # rebuild everything

For each duel in ``demo/demo_moments.json`` this writes, into ``demo/media/``:

    <duel>_position.png        the table both sides faced, before either played
    <duel>_<side>_shot.gif     that side's chosen stroke, played
    <duel>_<side>_after.png    the table once that stroke has settled
    <duel>_<side>_endgame.gif  every remaining shot, run together, with the result

The strokes are the ones in the logs, replayed through the simulator. The study ran
with zero playing noise, so this is exact rather than a re-enactment: the builder
asserts that each replayed stroke pots what the log says it potted, and refuses to
write a picture that disagrees with the record.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from cuemind.demo import theme
from cuemind.demo.moments import Moment, Side, load_all
from cuemind.demo.render import Clip, stroke_gif, table_png
from cuemind.sim.execute import Stroke, extract_events, simulate, warm_up
from cuemind.sim.state import TableState, to_system

ROOT = Path(__file__).resolve().parents[1]
MEDIA = ROOT / "demo" / "media"

#: Pixel size of a table picture. Two sit side by side on a 1080p screen.
WIDTH, HEIGHT = 900, 554


class ReplayMismatch(RuntimeError):
    """A replayed stroke did not reproduce what the log recorded."""


def _check(state: TableState, stroke: Stroke, expected: dict, where: str) -> None:
    events = extract_events(simulate(to_system(state), stroke))
    got = {b: p for b, p in events.pocketed.items() if b != "cue"}
    want = dict(expected.get("potted") or {})
    if got != want:
        raise ReplayMismatch(f"{where}: replay potted {got or '{}'}, log says {want or '{}'}")


def _state_after(state: TableState, stroke: Stroke) -> TableState:
    """The table once a stroke has settled, read back out of the simulation."""
    shot = simulate(to_system(state), stroke)
    balls = {}
    for bid, ball in shot.balls.items():
        if ball.state.s == 4:  # pocketed
            continue
        x, y = float(ball.state.rvw[0][0]), float(ball.state.rvw[0][1])
        balls[bid] = (x, y)
    cue = balls.pop("cue", state.cue)
    return state.model_copy(update={"cue": cue, "balls": balls})


def _side_tag(side: Side) -> str:
    return "team" if side.is_team else "single"


def _result_color(side: Side) -> str:
    return theme.RESULT["win"] if side.won else theme.RESULT["loss"]


def build_duel(moment: Moment, force: bool) -> list[Path]:
    written: list[Path] = []
    state = TableState.model_validate(moment.state)

    pos = MEDIA / f"{moment.key}_position.png"
    if force or not pos.exists():
        table_png(state, pos, width=WIDTH, height=HEIGHT,
                  caption="the position both reached")
        written.append(pos)

    for side in moment.sides():
        tag = _side_tag(side)
        stroke = Stroke(**side.stroke)
        _check(state, stroke, side.decision.raw["outcome"],
               f"{moment.key}/{tag} shot {side.decision.index}")

        gif = MEDIA / f"{moment.key}_{tag}_shot.gif"
        if force or not gif.exists():
            potted = side.decision.raw["outcome"].get("potted") or {}
            banner = f"POTTED {', '.join(potted)}" if potted else "MISSED"
            stroke_gif([Clip(state, stroke, f"{side.who}  ·  {side.label}")], gif,
                       width=WIDTH, height=HEIGHT,
                       banner=banner,
                       banner_color=theme.RESULT["win"] if potted else theme.RESULT["loss"])
            written.append(gif)

        after = MEDIA / f"{moment.key}_{tag}_after.png"
        if force or not after.exists():
            table_png(_state_after(state, stroke), after, width=WIDTH, height=HEIGHT,
                      caption="where that left the table")
            written.append(after)

        end = MEDIA / f"{moment.key}_{tag}_endgame.gif"
        if force or not end.exists():
            clips = []
            for shot in side.endgame:
                st = TableState.model_validate(shot.raw["state"])
                sk = Stroke(**shot.raw["executed"])
                _check(st, sk, shot.raw["outcome"], f"{moment.key}/{tag} shot {shot.index}")
                mine = shot.raw.get("system") not in (None, "Stat")
                who = side.who if mine else "Reference player"
                potted = shot.raw["outcome"].get("potted") or {}
                note = f"potted {', '.join(potted)}" if potted else "no pot"
                clips.append(Clip(st, sk, f"{who}  ·  {note}"))
            stroke_gif(clips, end, width=WIDTH, height=HEIGHT,
                       banner=side.result_text, banner_color=_result_color(side))
            written.append(end)
    return written


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--force", action="store_true", help="rebuild pictures that exist")
    args = ap.parse_args()

    warm_up()
    MEDIA.mkdir(parents=True, exist_ok=True)
    all_written: list[Path] = []
    for moment in load_all():
        print(f"\n{moment.title} - seed {moment.seed}, shot {moment.shot_index}")
        written = build_duel(moment, args.force)
        for p in written:
            print(f"   wrote {p.relative_to(ROOT)}  ({p.stat().st_size / 1024:.0f} KB)")
        if not written:
            print("   up to date")
        all_written += written

    manifest = MEDIA / "manifest.json"
    files = sorted(p.name for p in MEDIA.iterdir()
                   if p.suffix in (".png", ".gif"))
    manifest.write_text(json.dumps(
        {"_comment": "Written by experiments/build_demo_media.py; do not hand-edit.",
         "files": files}, indent=2) + "\n")
    total = sum((MEDIA / f).stat().st_size for f in files) / 1024 / 1024
    print(f"\n{len(files)} pictures, {total:.1f} MB total")


if __name__ == "__main__":
    main()
