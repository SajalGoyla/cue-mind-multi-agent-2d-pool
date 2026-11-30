"""How much of Stat+'s choice can be predicted from what the prompt shows? (PLAN_STAT_PLUS.md step 2)

Fits a conditional-logit (softmax over the menu) scorer on per-shot prompt features (the
3-stroke forecast numbers and simple geometry) and their interactions with the game situation
(balls left for me and the opponent, on the 8). Trains on 80% of the games and reports, on
the other 20%: agreement with Stat+ for Stat's formula and for the fitted scorer. The scorer's
weights are saved so it can be played as a bot ("distilled", the ceiling for any model that
reads the same prompt).

Usage:
    python experiments/learnability_statplus.py --labels results/statplus_labels/datagen_statp_rla.jsonl \
        --src results/raw_logs_lora_datagen.zip --out results/statplus_labels/learnability.json
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from relabel_statplus import records  # noqa: E402

BASE = ["p_pot", "p_scratch", "p_foul_only", "p_keep", "pot_x_next", "lose_x_threat",
        "is_safety", "ease"]
SITU = ["opp_close", "opp_on8", "me_on8"]


def situation(state: dict) -> dict:
    from cuemind.policies.stat_plus import balls_left
    from cuemind.sim.state import TableState

    s = TableState.model_validate(state)
    me = s.shooter
    opp = "P2" if me == "P1" else "P1"
    mine, theirs = balls_left(s, me), balls_left(s, opp)
    return {"opp_close": float(theirs <= 2), "opp_on8": float(theirs == 0), "me_on8": float(mine == 0)}


def cand_features(c: dict) -> list[float]:
    r = c.get("rollouts") or {}
    p_pot, p_scr, p_foul = r.get("p_pot", 0.0), r.get("p_scratch", 0.0), r.get("p_foul", 0.0)
    keep = r.get("p_keep_turn", 0.0)
    return [p_pot, p_scr, p_foul - p_scr, keep, p_pot * r.get("next_ease", 0.0),
            (1 - keep) * r.get("opp_threat", 0.0), float(c["shot_type"] != "pot"),
            (c.get("geometry") or {}).get("ease", 0.0)]


def features(rec: dict) -> tuple[list[str], np.ndarray]:
    sit = situation(rec["state"])
    rows = []
    for c in rec["candidates"]:
        b = cand_features(c)
        rows.append(b + [x * sit[s] for s in SITU for x in b])
    return [c["shot_id"] for c in rec["candidates"]], np.asarray(rows, float)


def stat_formula(X: np.ndarray) -> np.ndarray:
    # Stat: p_pot + 0.5 pot*next - 1.5 scratch - 1.0 foul_only - 0.6 lose*threat
    w = np.zeros(X.shape[1])
    w[0], w[4], w[1], w[2], w[5] = 1.0, 0.5, -1.5, -1.0, -0.6
    return X @ w


def fit(data, l2: float = 1e-3, epochs: int = 400, lr: float = 0.5) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    allX = np.vstack([X for _, X, _ in data])
    mu, sd = allX.mean(0), allX.std(0) + 1e-6
    w = np.zeros(allX.shape[1])
    for _ in range(epochs):
        g = np.zeros_like(w)
        for _, X, y in data:
            Z = (X - mu) / sd
            s = Z @ w
            p = np.exp(s - s.max())
            p /= p.sum()
            g += Z.T @ p - Z[y]
        w -= lr * (g / len(data) + l2 * w)
    return w, mu, sd


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--labels", required=True)
    ap.add_argument("--src", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    lab = {(x["game_id"], x["shot_index"]): x for x in
           (json.loads(line) for line in Path(a.labels).read_text(encoding="utf-8").splitlines())}
    data, games = [], []
    for r in records(a.src):
        x = lab.get((r["game_id"], r["shot_index"]))
        if x is None or len(r["candidates"]) < 2:
            continue
        ids, X = features(r)
        data.append((r["game_id"], X, ids.index(x["label"])))
        games.append(r["game_id"])
    uniq = sorted(set(games))
    rng = np.random.default_rng(0)
    test_games = set(rng.choice(uniq, size=max(1, len(uniq) // 5), replace=False))
    train = [d for d in data if d[0] not in test_games]
    test = [d for d in data if d[0] in test_games]
    w, mu, sd = fit(train)
    acc_fit = np.mean([int(np.argmax(((X - mu) / sd) @ w) == y) for _, X, y in test])
    acc_stat = np.mean([int(np.argmax(stat_formula(X)) == y) for _, X, y in test])
    names = BASE + [f"{b}*{s}" for s in SITU for b in BASE]
    res = {"positions": len(data), "train": len(train), "test": len(test),
           "agree_stat_formula": round(float(acc_stat), 4), "agree_fitted": round(float(acc_fit), 4),
           "weights": dict(zip(names, np.round(w / sd, 5).tolist())),
           "bias": float(-(mu / sd) @ w), "mu": mu.tolist(), "sd": sd.tolist(), "w_std": w.tolist()}
    Path(a.out).write_text(json.dumps(res, indent=1), encoding="utf-8")
    print(f"positions {len(data)} (test {len(test)}): agreement with Stat+ on held-out games: "
          f"Stat's formula {acc_stat:.1%}, fitted prompt-only scorer {acc_fit:.1%}")


if __name__ == "__main__":
    main()
