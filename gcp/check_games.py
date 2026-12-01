"""Check a short game run before the main run: every game finished, LLM fallbacks within limit.

    python gcp/check_games.py <results dir> <expected games> <max fallback rate>
"""
import glob
import json
import statistics as st
import sys

d, expected, max_fb = sys.argv[1], int(sys.argv[2]), float(sys.argv[3])
games = [json.loads(line) for line in open(f"{d}/games.jsonl") if line.strip()]
ok = sum(g["status"] in ("finished", "shot_cap") for g in games)
dec = [r for p in glob.glob(f"{d}/raw/*.jsonl") for r in map(json.loads, open(p))
       if r["kind"] == "decision" and r["system"] in ("SA", "MA", "SA-test", "MA-test")]
fb = sum(bool(r.get("fallback")) for r in dec) / max(len(dec), 1)
for system in ("SA", "MA", "SA-test", "MA-test"):
    lat = [r["decision_latency_s"] for r in dec if r["system"] == system]
    if lat:
        print(f"{system}: {len(lat)} decisions, {st.mean(lat):.1f} s/decision")
print(f"games ok {ok}/{len(games)} (expected {expected}), LLM fallback rate {fb:.1%} (max {max_fb:.0%})")
sys.exit(0 if len(games) == expected and ok == expected and fb <= max_fb else 1)
