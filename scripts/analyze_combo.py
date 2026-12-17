"""Compare / combine scorers on the same matching items.

Each input is "path:metric" (a results/matching_*.jsonl file and a column), or "listwise:path" for the
listwise judge (probabilities in candidate order own, other1..4 — same candidates as run_matching with the
same seed). For every scorer and for the mean of per-item z-scores of every subset, prints win / top-1.

usage: python scripts/analyze_combo.py results/matching_qwen3-4b-it.jsonl:sim_corr \
           results/matching_qwen3-4b-it_exl.jsonl:exl_corr listwise:results/listwise_qwen3-4b-it.jsonl
"""

import itertools
import json
import sys
from collections import defaultdict

import numpy as np


def load(spec):
    if spec.startswith("listwise:"):
        out = {}
        for l in open(spec.split(":", 1)[1]):
            r = json.loads(l)
            if r["task"] == "matching":
                out[r["item"]] = np.array(r["probs"])
        return out
    path, metric = spec.rsplit(":", 1)
    items = defaultdict(list)
    for l in open(path):
        r = json.loads(l)
        v = r.get(metric)
        items[r["item"]].append((0 if r["kind"] == "own" else 1, v if v is not None else np.nan))
    return {k: np.array([v for _, v in sorted(vs, key=lambda x: x[0])], dtype=float) for k, vs in items.items()}


def stats(d):
    w, t = [], []
    for v in d.values():
        if len(v) < 2 or np.isnan(v).any():
            continue
        w.append(np.mean(v[0] > v[1:]) + 0.5 * np.mean(v[0] == v[1:]))
        t.append(float(v[0] > v[1:].max()))
    return np.mean(w), np.mean(t), len(w)


def z(v):
    s = v.std()
    return (v - v.mean()) / s if s > 0 else v * 0


def main(specs):
    ds = {s: load(s) for s in specs}
    common = set.intersection(*[set(d) for d in ds.values()])
    ds = {s: {k: d[k] for k in common} for s, d in ds.items()}
    print(f"{len(common)} common items")
    for r in range(1, len(specs) + 1):
        for combo in itertools.combinations(specs, r):
            comb = {k: np.mean([z(ds[s][k]) for s in combo], axis=0) for k in common}
            w, t, n = stats(comb)
            print(f"win={w:.3f} top1={t:.3f} n={n}  " + " + ".join(c.split("/")[-1] for c in combo))


if __name__ == "__main__":
    main(sys.argv[1:])
