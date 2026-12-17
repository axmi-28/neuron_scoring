"""Are confident orderings right? For every (own, unrelated) pair in a matching run, paired bootstrap
P(own > other) over examples; report coverage and accuracy of the orderings called at several confidence levels.
usage: python scripts/analyze_confidence.py results/matching_X.jsonl <sim> [placeholder | exl]"""

import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from nscore.metrics import paired_bootstrap  # noqa: E402
from scripts.analyze_budget import load_sim  # noqa: E402

path, sim = sys.argv[1], sys.argv[2]
extra = sys.argv[3] if len(sys.argv) > 3 else None
ph = {"mode": "exl"} if extra == "exl" else ({"ph": extra} if extra else {})
items = defaultdict(dict)
for l in open(path):
    r = json.loads(l)
    key = {"sim": sim, "text": r["text"], "n": [r["layer"], r["index"], r["scored_pole"]], "set": "v1", **ph} if extra == "exl" else {"sim": sim, "fs": 1, "text": r["text"], "n": [r["layer"], r["index"], r["scored_pole"]], "set": "v1", **ph}
    s = load_sim(key)
    if s is not None:
        items[r["item"]].setdefault(r["kind"], []).append((r["scored_pole"], s))
ps = []
for it in items.values():
    if "own" not in it:
        continue
    pole, own = it["own"][0]
    for opole, o in it.get("other", []):
        if opole == pole and len(o.true) == len(own.true):
            ps.append(paired_bootstrap(own, o, 300))
ps = np.array(ps)
print(f"{len(ps)} pairs")
for c in [0.5, 0.8, 0.9, 0.95]:
    called = (ps > c) | (ps < 1 - c)
    acc = np.mean(ps[called] > c) if called.any() else float("nan")
    print(f"confidence {c:.2f}: called {called.mean():.2f} of pairs, own ranked first in {acc:.3f} of called")
