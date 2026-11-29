"""How much of Stat's choice can be learned from what the v2 prompt shows? (LoRA gate follow-up)

    python experiments/ceiling_lora3b.py [--sft results/lora3b_artifacts/sft]

The v2 menu describes each shot in words (type, ball, pocket, speed, spin, cut angle, a coarse
easy/moderate/hard label) plus the table layout. Stat chooses by simulated forecasts (pot chance,
scratch and foul chance, next-shot ease, opponent's chances) that the prompt does not show.

This fits a simple ranking model (conditional logit: softmax over the candidates in a position)
on features parsed from the exact SA prompt text of the 4,000 training positions, and scores it on
the 200 held-out gate positions, the same ones the LoRA gate used. Its accuracy estimates how far
the visible text alone predicts Stat's choice. With the forecasts visible, Stat's choice is a fixed
formula of them, so agreement would be 100 % by construction.
"""

from __future__ import annotations

import argparse
import json
import math
import re
from pathlib import Path

import numpy as np

from cuemind.candidates.model import Candidate
from cuemind.llm import promptlib as P
from cuemind.sim.state import TableState

POT = re.compile(r"Pot (\d+) into the (.+?), (\w+) speed, (\w+); cut (\d+) deg, (\w+) geometry\.$")
SAFE = re.compile(r"Safety: play (\w+) into ball (\d+) \(cut (\d+) deg\), nothing called\.$")
LEFT = re.compile(r"Your balls left \((\d+)\)")


def parse(prompt: str) -> tuple[list[str], list[dict], dict]:
    menu = prompt.split("## Candidate shots\n", 1)[1].split("\n\n", 1)[0]
    ids, shots = [], []
    for line in menu.splitlines():
        sid, d = line.split(" | ", 1)
        ids.append(sid)
        if m := POT.match(d):
            shots.append({"t": "pot", "ball": m[1], "pocket": "side" if "side" in m[2] else "corner",
                          "pw": m[3], "sp": m[4], "cut": int(m[5]), "geo": m[6]})
        elif m := SAFE.match(d):
            shots.append({"t": "safety", "pw": m[1], "cut": int(m[3])})
        else:
            shots.append({"t": "contact"})
    m = LEFT.search(prompt)
    ctx = {"left": int(m[1]) if m else 0, "bih": "ball in hand" in prompt}
    return ids, shots, ctx


def features(shots: list[dict], ctx: dict) -> list[tuple[list[str], list[float]]]:
    pots = [s for s in shots if s["t"] == "pot"]
    cuts = sorted(s["cut"] for s in pots)
    min_cut = cuts[0] if cuts else 90
    left = "0" if ctx["left"] == 0 else "1-2" if ctx["left"] <= 2 else "3+"
    npot = "0" if not pots else "1-3" if len(pots) <= 3 else "4+"
    mc = "none" if not pots else "easy" if min_cut <= 15 else "mid" if min_cut <= 40 else "hard"
    out = []
    for s in shots:
        if s["t"] == "pot":
            cat = [f"pot|pw={s['pw']}", f"pot|sp={s['sp']}", f"pot|geo={s['geo']}", f"pot|pk={s['pocket']}",
                   f"pot|pw={s['pw']}|sp={s['sp']}", f"pot|geo={s['geo']}|pw={s['pw']}",
                   f"pot|geo={s['geo']}|sp={s['sp']}", f"pot|pk={s['pocket']}|geo={s['geo']}",
                   f"pot|eight={s['ball'] == '8'}", f"pot|left={left}", f"pot|left={left}|geo={s['geo']}",
                   f"pot|bih={ctx['bih']}", f"pot|mincut={s['cut'] == min_cut}"]
            c = s["cut"] / 90
            num = [c, c * c, (s["cut"] - min_cut) / 90, cuts.index(s["cut"]) / max(len(cuts), 1)]
        elif s["t"] == "safety":
            cat = ["safety", f"saf|pw={s['pw']}", f"saf|left={left}", f"saf|npot={npot}", f"saf|mincut={mc}",
                   f"saf|bih={ctx['bih']}"]
            num = [0.0, 0.0, 0.0, 0.0]
        else:
            cat = ["contact", f"con|npot={npot}", f"con|mincut={mc}"]
            num = [0.0, 0.0, 0.0, 0.0]
        out.append((cat, num))
    return out


def design(rows, vocab=None):
    if vocab is None:
        vocab = sorted({f for feats, _ in rows for cat, _ in feats for f in cat})
    idx = {f: i for i, f in enumerate(vocab)}
    mats, ys = [], []
    for feats, y in rows:
        X = np.zeros((len(feats), len(vocab) + 4))
        for j, (cat, num) in enumerate(feats):
            for f in cat:
                if f in idx:
                    X[j, idx[f]] = 1.0
            X[j, len(vocab):] = num
        mats.append(X)
        ys.append(y)
    return mats, ys, vocab


def fit(mats, ys, lam: float, iters: int = 600, lr: float = 0.05) -> np.ndarray:
    w = np.zeros(mats[0].shape[1])
    m, v = np.zeros_like(w), np.zeros_like(w)
    for t in range(1, iters + 1):
        g = 2 * lam * w
        for X, y in zip(mats, ys):
            s = X @ w
            p = np.exp(s - s.max())
            p /= p.sum()
            g += (X.T @ p - X[y]) / len(mats)
        m = 0.9 * m + 0.1 * g
        v = 0.999 * v + 0.001 * g * g
        w -= lr * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)
    return w


def accuracy(w, mats, ys) -> float:
    return float(np.mean([int(np.argmax(X @ w)) == y for X, y in zip(mats, ys)]))


def wilson(k: int, n: int, z: float = 1.959964) -> tuple[float, float]:
    p, d = k / n, 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return c - h, c + h


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sft", default="results/lora3b_artifacts/sft")
    a = ap.parse_args()
    sft = Path(a.sft)

    train = []
    for line in open(sft / "sa.jsonl", encoding="utf-8"):
        msgs = json.loads(line)["messages"]
        ids, shots, ctx = parse(msgs[1]["content"])
        train.append((features(shots, ctx), ids.index(json.loads(msgs[-1]["content"])["shot_id"])))
    gate = []
    for line in open(sft / "gate.jsonl", encoding="utf-8"):
        r = json.loads(line)
        cands = [Candidate.model_validate(c) for c in r["candidates"]]
        text = P.user_single(P.decision_context_text(TableState.model_validate(r["state"]), cands,
                                                     r["history"], r["ball_in_hand"]))
        ids, shots, ctx = parse(text)
        gate.append((features(shots, ctx), ids.index(r["best"])))

    Xtr, ytr, vocab = design(train)
    Xg, yg, _ = design(gate, vocab)
    print(f"{len(train)} training positions, {len(gate)} gate positions, {len(vocab) + 4} features")

    folds = 5
    best = None
    for lam in (1e-4, 1e-3, 1e-2):
        accs = []
        for f in range(folds):
            tr = [i for i in range(len(Xtr)) if i % folds != f]
            va = [i for i in range(len(Xtr)) if i % folds == f]
            w = fit([Xtr[i] for i in tr], [ytr[i] for i in tr], lam)
            accs.append(accuracy(w, [Xtr[i] for i in va], [ytr[i] for i in va]))
        cv = float(np.mean(accs))
        print(f"  L2 {lam:g}: 5-fold accuracy on training positions {cv:.1%}")
        if best is None or cv > best[1]:
            best = (lam, cv)
    w = fit(Xtr, ytr, best[0])
    k = sum(int(np.argmax(X @ w)) == y for X, y in zip(Xg, yg))
    lo, hi = wilson(k, len(Xg))
    print(f"Text-only ranker (L2 {best[0]:g}): agrees with Stat on {k}/{len(Xg)} gate positions = "
          f"{k / len(Xg):.1%}, 95% Wilson CI [{lo:.1%}, {hi:.1%}]; in-sample {accuracy(w, Xtr, ytr):.1%}")
    chance = float(np.mean([1 / len(X) for X in Xg]))
    print(f"Random pick: {chance:.1%} expected")


if __name__ == "__main__":
    main()
