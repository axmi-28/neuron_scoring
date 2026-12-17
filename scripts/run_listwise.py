"""Listwise judge on the two meta-evaluations.

(a) matching: same items and same 4 unrelated candidates as run_matching.py (same seed), all 5 labels judged
    together -> win rate / top-1 of the own label.
(b) sanity: own vs. broader vs. narrower (3 candidates) -> P(own preferred over each).

usage: python scripts/run_listwise.py --sim qwen3-4b-it
"""

import argparse
import json
import random
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from nscore.examples import scoring_set  # noqa: E402
from nscore.models import resolve  # noqa: E402
from nscore.scorers.listwise import judge  # noqa: E402
from scripts.run_matching import items_from  # noqa: E402


def typical(exs):
    return float(np.median([e.max_act for e in exs if e.source == "top"]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sim", default="qwen3-4b-it")
    ap.add_argument("--n-items", type=int, default=40)
    ap.add_argument("--k", type=int, default=4)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    mp = resolve(args.sim)
    rows = [json.loads(l) for l in open(ROOT / "data" / "neurons.jsonl")]
    items = items_from(rows)
    rng = random.Random(args.seed)
    rng.shuffle(items)
    items = items[: args.n_items]
    pool = items_from(rows)
    out = (ROOT / "results" / f"listwise_{args.sim}.jsonl").open("w")
    t0 = time.time()
    for n, it in enumerate(items):
        others = [o for o in pool if (o["layer"], o["index"]) != (it["layer"], it["index"])]
        cands = [it] + rng.sample(others, args.k)
        pole = "POSITIVE" if it["pole"] == "BOTH" else it["pole"]
        exs = scoring_set("qwen3-8b", it["layer"], it["index"], pole)
        if not any(e.source == "top" for e in exs):  # dead neuron (nscore.data.neuron_status)
            continue
        p = judge([c["text"] for c in cands], exs, mp, typical(exs))
        out.write(json.dumps({"task": "matching", "item": n, "pole": it["pole"], "type": it["type"], "probs": p.tolist()}) + "\n")
        out.flush()
        print(f"[m {n + 1}] {time.time() - t0:.0f}s own={p[0]:.2f} max_other={p[1:].max():.2f}", file=sys.stderr)
    by_id = {it["id"]: it for it in pool}
    for n, v in enumerate(json.loads(l) for l in open(ROOT / "data" / "variants.jsonl")):
        it = by_id.get(v["id"])
        if not it or not all(v.get(k) for k in ("broader", "narrower")):
            continue
        pole = "POSITIVE" if it["pole"] == "BOTH" else it["pole"]
        exs = scoring_set("qwen3-8b", it["layer"], it["index"], pole)
        if not any(e.source == "top" for e in exs):
            continue
        p = judge([v["text"], v["broader"], v["narrower"]], exs, mp, typical(exs))
        out.write(json.dumps({"task": "sanity", "id": v["id"], "pole": it["pole"], "probs": p.tolist()}) + "\n")
        out.flush()
        print(f"[s {n + 1}] {time.time() - t0:.0f}s own={p[0]:.2f} broad={p[1]:.2f} narrow={p[2]:.2f}", file=sys.stderr)


def summarize(path):
    rows = [json.loads(l) for l in open(path)]
    m = [np.array(r["probs"]) for r in rows if r["task"] == "matching"]
    s = [np.array(r["probs"]) for r in rows if r["task"] == "sanity"]
    if m:
        win = np.mean([np.mean(p[0] > p[1:]) for p in m])
        top1 = np.mean([p[0] > p[1:].max() for p in m])
        neg = [np.mean(p[0] > p[1:]) for p, r in zip(m, [r for r in rows if r["task"] == "matching"]) if r["pole"] == "NEGATIVE"]
        print(f"matching n={len(m)} win={win:.3f} top1={top1:.3f} NEG win={np.mean(neg):.3f} (n={len(neg)})")
    if s:
        print(f"sanity n={len(s)} own>broader={np.mean([p[0] > p[1] for p in s]):.3f} own>narrower={np.mean([p[0] > p[2] for p in s]):.3f} own best={np.mean([p[0] > max(p[1], p[2]) for p in s]):.3f}")


if __name__ == "__main__":
    if len(sys.argv) > 2 and sys.argv[1] == "--summarize":
        summarize(sys.argv[2])
    else:
        main()
