"""Permutation falsifier over a matching run (cached simulations, no GPU): fraction of own vs. unrelated labels
with p < .05, and median p. usage: python scripts/analyze_falsifier.py results/matching_X.jsonl <sim> [placeholder]"""

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from nscore.metrics import permutation_p  # noqa: E402
from scripts.analyze_budget import load_sim  # noqa: E402

path, sim = sys.argv[1], sys.argv[2]
ph = {"ph": sys.argv[3]} if len(sys.argv) > 3 else {}
ps = {"own": [], "other": []}
for l in open(path):
    r = json.loads(l)
    s = load_sim({"sim": sim, "fs": 1, "text": r["text"], "n": [r["layer"], r["index"], r["scored_pole"]], "set": "v1", **ph})
    if s is not None:
        ps[r["kind"]].append(permutation_p(s, 200))
for k, v in ps.items():
    v = np.array(v)
    print(f"{k:6s} n={len(v):3d}  p<.05: {np.mean(v < .05):.2f}   median p: {np.median(v):.3f}")
