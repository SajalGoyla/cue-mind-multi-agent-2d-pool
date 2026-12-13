"""Draw the table and turn logged strokes into animated GIFs for the demo.

The demo shows motion rather than prose, so the shots it talks about are rendered
ahead of time into GIFs that the app simply displays. That keeps the talk's app free
of the physics engine - it only loads pictures - while the pictures themselves come
from re-simulating the exact strokes in the archived logs.

Re-simulation is exact: the study ran with zero playing noise, so a logged
``executed`` stroke replayed from its logged position reproduces the logged outcome
(``tests/unit/test_demo_render.py`` checks this on every shot it draws).

Rendering is matplotlib rather than the Plotly view in :mod:`cuemind.viz.table_plot`,
because turning frames into a GIF wants a raster canvas, not a browser.

This module is the only part of :mod:`cuemind.demo` that needs pooltool, so it is
deliberately *not* imported from the package's ``__init__``.
"""

from __future__ import annotations

import io
import math
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import Circle, FancyBboxPatch, Rectangle  # noqa: E402
from PIL import Image  # noqa: E402

from cuemind.demo import theme  # noqa: E402
from cuemind.sim.execute import Stroke  # noqa: E402
from cuemind.sim.state import BALL_R, TABLE, TABLE_L, TABLE_W, TableState  # noqa: E402
from cuemind.sim.trajectories import trajectories  # noqa: E402

#: Wooden surround drawn outside the cloth, in table metres.
PAD = 0.075

#: Clear space kept above and below the wood for the clip title and caption.
CAPTION_BAND = 0.085

#: Ball face colours, by rack number. Stripes reuse their solid's hue with a white belt.
BALL_FACE = {1: "#F5C518", 2: "#1F4FD1", 3: "#D62020", 4: "#7B2FA0",
             5: "#F07C00", 6: "#138A36", 7: "#8B1F1F", 8: "#15151A"}

#: How long one animation frame lasts, in milliseconds.
FRAME_MS = 40

#: Frames held at the end of a GIF so the final table state can be read. Long, because
#: this resting frame - banner and all - is how the demo shows where the shot left the
#: table; there is no separate still.
HOLD_FRAMES = 60


def _p(x: float, y: float) -> tuple[float, float]:
    """Table metres -> plot metres. The identity, and deliberately so.

    pooltool's frame has ``x`` across the short side (0 to 0.99 m, 4 diamonds) and
    ``y`` along the long side (0 to 1.98 m, 8 diamonds), and every pocket name the
    experiment uses is read off that frame: "top" means high ``y``, "right" means high
    ``x``. The prompts the models read are built from those same names
    (:func:`cuemind.candidates.describe.describe`) and from coordinates in that frame,
    and the report's figures (:mod:`cuemind.viz.table_plot`) draw ``x`` horizontal and
    ``y`` vertical.

    So the table is drawn **upright**: that is the one orientation in which every
    pocket is where its name says it is, and it is the orientation the paper uses.
    Turning the picture would turn the names with it and put the demo at odds with
    both the prompts and the figures. This indirection exists so that the choice is
    stated in one place rather than assumed in twenty.
    """
    return x, y


def screen_corner(pocket_x: float, pocket_y: float) -> str:
    """Where a pocket appears to a viewer, as ``"<vertical>-<horizontal>"``.

    Derived from :func:`_p` rather than hard-coded, so it cannot drift from the
    projection. ``tests/unit/test_demo_render.py`` checks this against the names the
    experiment itself uses.
    """
    sx, sy = _p(pocket_x, pocket_y)
    vertical = "top" if sy > TABLE_L / 2 else "bottom"
    if abs(sy - TABLE_L / 2) < TABLE_L / 4:
        return f"{'left' if sx < TABLE_W / 2 else 'right'}-side"
    return f"{vertical}-{'right' if sx > TABLE_W / 2 else 'left'}"


def ball_colors(bid: str) -> tuple[str, str, bool]:
    """``(face, edge, is_stripe)`` for a ball id; the cue ball is ivory."""
    if bid == "cue":
        return "#F7F4EA", "#B9B2A0", False
    n = int(bid)
    if n <= 8:
        return BALL_FACE[n], "#0B0B0D", False
    return BALL_FACE[n - 8], "#0B0B0D", True


def _canvas(width_px: int, height_px: int, dpi: int = 100):
    """A figure sized in pixels, holding one axes drawn in table metres."""
    fig = plt.figure(figsize=(width_px / dpi, height_px / dpi), dpi=dpi)
    fig.patch.set_facecolor(theme.INK_DEEP)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(-PAD, TABLE_W + PAD)
    ax.set_ylim(-PAD - CAPTION_BAND, TABLE_L + PAD + CAPTION_BAND)
    ax.set_aspect("equal")
    ax.axis("off")
    return fig, ax


def _draw_table(ax) -> None:
    """Rail, cloth, pockets and diamonds - everything that never moves."""
    ax.add_patch(FancyBboxPatch(
        (-PAD * 0.82, -PAD * 0.82), TABLE_W + 1.64 * PAD, TABLE_L + 1.64 * PAD,
        boxstyle="round,pad=0,rounding_size=0.03",
        facecolor=theme.RAIL, edgecolor=theme.RAIL_DARK, linewidth=2, zorder=0))
    ax.add_patch(Rectangle((0, 0), TABLE_W, TABLE_L, facecolor="#17603F",
                           edgecolor="#0A3B27", linewidth=1.6, zorder=1))
    for p in TABLE.pockets.values():
        cx, cy = _p(float(p.center[0]), float(p.center[1]))
        ax.add_patch(Circle((cx, cy), float(p.radius), facecolor="#07140E",
                            edgecolor="#000000", linewidth=1.0, zorder=2))
    dot = dict(facecolor="#E8DFC4", edgecolor="none", zorder=3)
    for i in range(1, 4):                      # 3 diamonds on each short rail (top, bottom)
        for end in (-PAD * 0.45, TABLE_L + PAD * 0.45):
            ax.add_patch(Circle((TABLE_W * i / 4, end), 0.0055, **dot))
    for j in range(1, 8):                      # 7 diamonds on each long rail (left, right)
        for side in (-PAD * 0.45, TABLE_W + PAD * 0.45):
            ax.add_patch(Circle((side, TABLE_L * j / 8), 0.0055, **dot))


def _draw_ball(ax, bid: str, tx: float, ty: float, *, alpha: float = 1.0,
               label: bool = True, zorder: float = 10) -> None:
    """Draw one ball, given its position in *table* coordinates."""
    x, y = _p(tx, ty)
    face, edge, stripe = ball_colors(bid)
    ax.add_patch(Circle((x + 0.004, y - 0.004), BALL_R, facecolor="#06120C", alpha=0.33 * alpha,
                        edgecolor="none", zorder=zorder - 0.2))
    if stripe:
        ax.add_patch(Circle((x, y), BALL_R, facecolor="#FAF7EC", edgecolor=edge,
                            linewidth=0.8, alpha=alpha, zorder=zorder))
        belt = Rectangle((x - BALL_R, y - BALL_R * 0.54), 2 * BALL_R, BALL_R * 1.08,
                         facecolor=face, edgecolor="none", alpha=alpha, zorder=zorder + 0.1)
        ax.add_patch(belt)
        belt.set_clip_path(Circle((x, y), BALL_R, transform=ax.transData))
    else:
        ax.add_patch(Circle((x, y), BALL_R, facecolor=face, edgecolor=edge,
                            linewidth=0.8, alpha=alpha, zorder=zorder))
    ax.add_patch(Circle((x - BALL_R * 0.3, y + BALL_R * 0.33), BALL_R * 0.26,
                        facecolor="#FFFFFF", alpha=0.42 * alpha, edgecolor="none",
                        zorder=zorder + 0.3))
    if label and bid != "cue":
        ax.add_patch(Circle((x, y), BALL_R * 0.54, facecolor="#FAF7EC", edgecolor="none",
                            alpha=alpha, zorder=zorder + 0.4))
        ax.text(x, y, bid, ha="center", va="center", fontsize=6.8, fontweight="bold",
                color="#15151A", alpha=alpha, zorder=zorder + 0.5)


def _draw_balls(ax, xy: dict[str, tuple[float, float]]) -> None:
    for bid, (x, y) in xy.items():
        if x is None or (isinstance(x, float) and math.isnan(x)):
            continue
        _draw_ball(ax, bid, x, y)


def _fig_to_image(fig) -> Image.Image:
    buf = io.BytesIO()
    fig.savefig(buf, format="png", facecolor=fig.get_facecolor())
    plt.close(fig)
    buf.seek(0)
    return Image.open(buf).convert("RGB")


def table_png(state: TableState, path: Path, *, width: int = 560, height: int = 1130,
              aim: tuple[float, float] | None = None, aim_color: str = theme.GOLD,
              caption: str = "") -> Path:
    """One still frame of a position, optionally with an aim line drawn from the cue."""
    fig, ax = _canvas(width, height)
    _draw_table(ax)
    if aim is not None:
        cx, cy = _p(*state.cue)
        ax0, ay0 = _p(*aim)
        ax.plot([cx, ax0], [cy, ay0], color=aim_color, linewidth=1.8,
                linestyle=(0, (5, 4)), alpha=0.9, zorder=6)
    _draw_balls(ax, {"cue": state.cue, **{b: tuple(p) for b, p in state.balls.items()}})
    if caption:
        ax.text(TABLE_W / 2, -PAD - CAPTION_BAND / 2, caption, ha="center", va="center",
                fontsize=9.5, color=theme.CREAM, zorder=20)
    path.parent.mkdir(parents=True, exist_ok=True)
    _fig_to_image(fig).save(path)
    return path


@dataclass(frozen=True, slots=True)
class Clip:
    """One stroke to animate: the table it is played from and the stroke itself."""

    state: TableState
    stroke: Stroke
    caption: str = ""


def _frames_for(clip: Clip, fps: int) -> tuple[list[dict], dict]:
    traj = trajectories(clip.state, clip.stroke, fps=fps)
    n = len(traj["t"])
    frames = []
    for i in range(n):
        frames.append({b: (d["x"][i], d["y"][i]) for b, d in traj["balls"].items()})
    return frames, traj


def _render_sequence(clips: Sequence[Clip], width: int, height: int, fps: int,
                     trail: int, banner: str, banner_color: str,
                     mark_cue: str = "") -> list[Image.Image]:
    images: list[Image.Image] = []
    for ci, clip in enumerate(clips):
        frames, _ = _frames_for(clip, fps)
        last = len(frames) - 1
        for i, xy in enumerate(frames):
            fig, ax = _canvas(width, height)
            _draw_table(ax)
            for back in range(max(0, i - trail), i):
                a = 0.10 + 0.16 * (back - max(0, i - trail)) / max(1, trail)
                px, py = frames[back].get("cue", (None, None))
                if px is not None and not math.isnan(px):
                    ax.add_patch(Circle(_p(px, py), BALL_R * 0.72, facecolor=theme.GOLD,
                                        alpha=a, edgecolor="none", zorder=5))
            _draw_balls(ax, xy)
            if clip.caption:
                ax.text(TABLE_W / 2, TABLE_L + PAD + CAPTION_BAND / 2, clip.caption,
                        ha="center", va="center", fontsize=10.5,
                        color=theme.CREAM_BRIGHT, fontweight="bold", zorder=20)
            is_final = (ci == len(clips) - 1) and (i == last)
            if is_final and mark_cue:
                cx, cy = xy.get("cue", (None, None))
                if cx is not None and not math.isnan(cx):
                    px, py = _p(cx, cy)
                    for grow, alpha in ((2.6, 0.95), (3.6, 0.45)):
                        ax.add_patch(Circle((px, py), BALL_R * grow, fill=False,
                                            edgecolor=theme.GOLD, linewidth=2.0,
                                            alpha=alpha, zorder=24))
                    ax.text(px, py - BALL_R * 5.0, mark_cue, ha="center", va="center",
                            fontsize=9.5, color=theme.GOLD, fontweight="bold", zorder=25)
            if is_final and banner:
                ax.text(TABLE_W / 2, TABLE_L / 2, banner, ha="center", va="center",
                        fontsize=24, fontweight="bold", color=banner_color, zorder=30,
                        bbox=dict(boxstyle="round,pad=0.5", facecolor=theme.INK_DEEP,
                                  edgecolor=banner_color, linewidth=2.2, alpha=0.93))
            images.append(_fig_to_image(fig))
        if ci < len(clips) - 1:
            images.extend([images[-1]] * 4)
    images.extend([images[-1]] * HOLD_FRAMES)
    return images


def stroke_gif(clips: Sequence[Clip], path: Path, *, width: int = 560, height: int = 1130,
               fps: int = 25, trail: int = 9, banner: str = "",
               banner_color: str = theme.GOLD, mark_cue: str = "") -> Path:
    """Render one or more strokes, played back to back, into a looping GIF.

    ``mark_cue`` rings the cue ball on the closing frame and labels it. Where two
    systems pot the same ball and differ only in speed, the resting place of the cue
    ball *is* the difference, and a white ball on green does not announce itself.
    """
    if not clips:
        raise ValueError("stroke_gif needs at least one clip")
    images = _render_sequence(clips, width, height, fps, trail, banner, banner_color,
                              mark_cue)
    path.parent.mkdir(parents=True, exist_ok=True)
    images[0].save(path, save_all=True, append_images=images[1:], duration=FRAME_MS,
                   loop=0, optimize=True)
    return path
