"""Pooled own-vs-unrelated AUROC under one global threshold: raw score vs. per-neuron null calibration.
For each label, its null = the OTHER unrelated labels scored on the same neuron (leave-one-out, so a label
is never in its own null). usage: python scripts/analyze_calibration.py results/matching_X.jsonl:metric [...]"""

import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from nscore.metrics import auroc  # noqa: E402


def run(spec):
    path, metric = spec.rsplit(":", 1)
    items = defaultdict(list)
    for l in open(path):
        r = json.loads(l)
        if r.get(metric) is not None and not np.isnan(r[metric]):
            items[r["item"]].append((r["kind"] == "own", r[metric]))
    raw, zs, pct, y = [], [], [], []
    for rows in items.values():
        others = [v for o, v in rows if not o]
        for i, (own, v) in enumerate(rows):
            null = [u for j, (o, u) in enumerate(rows) if not o and j != i][:3]
            if len(null) < 2:
                continue
            raw.append(v)
            zs.append((v - np.mean(null)) / (np.std(null) + 1e-3))
            pct.append(np.mean([v > u for u in null]) + 0.5 * np.mean([v == u for u in null]))
            y.append(own)
    y = np.array(y)
    print(f"{spec.split('/')[-1]:55s} raw {auroc(np.array(raw), y):.3f} | LOO z {auroc(np.array(zs), y):.3f} | LOO pct {auroc(np.array(pct), y):.3f}")


if __name__ == "__main__":
    for s in sys.argv[1:]:
        run(s)
