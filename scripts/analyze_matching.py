"""Summarize results/matching_*.jsonl: for each metric, how often the own explanation beats others.

win   = mean over items of P(own > other) (ties count 1/2)   -- chance 0.5
top1  = fraction of items where own is strictly the best of 1+K  -- chance 1/(1+K)
Bootstrap 95% CI over items. Broken down by the explanation's pole.

usage: python scripts/analyze_matching.py results/matching_qwen3-1.7b.jsonl [more files...]
"""

import json
import sys
from collections import defaultdict

import numpy as np

METRICS = ["sim_corr", "exl_corr", "exl_auprc", "exl_auroc", "sim_corr_top", "token_auprc", "ex_corr", "ex_auprc", "ex_auroc", "top_vs_rest_auroc", "legacy_bacc", "legacy_auroc"]


def load(path):
    items = defaultdict(lambda: {"own": None, "others": []})
    for l in open(path):
        r = json.loads(l)
        key = r["item"]
        if r["kind"] == "own":
            items[key]["own"] = r
        else:
            items[key]["others"].append(r)
    return [v for v in items.values() if v["own"] and v["others"]]


def stats(items, m, rng):
    wins, top1 = [], []
    for it in items:
        o = it["own"].get(m)
        others = [x.get(m) for x in it["others"]]
        if o is None or np.isnan(o) or any(x is None or np.isnan(x) for x in others):
            continue
        w = np.mean([1.0 if o > x else 0.5 if o == x else 0.0 for x in others])
        wins.append(w)
        top1.append(float(all(o > x for x in others)))
    if not wins:
        return None
    wins, top1 = np.array(wins), np.array(top1)
    boots = [wins[rng.integers(0, len(wins), len(wins))].mean() for _ in range(1000)]
    return wins.mean(), np.percentile(boots, 2.5), np.percentile(boots, 97.5), top1.mean(), len(wins)


def main():
    rng = np.random.default_rng(0)
    for path in sys.argv[1:]:
        items = load(path)
        k = len(items[0]["others"]) if items else 0
        print(f"\n## {path}  ({len(items)} items, K={k} distractor explanations each; top1 chance = {1 / (1 + k):.2f})\n")
        print("| metric | win rate (all) | 95% CI | top-1 | win (POSITIVE) | win (NEGATIVE) | n |")
        print("|---|---|---|---|---|---|---|")
        for m in METRICS:
            s = stats(items, m, rng)
            if s is None:
                continue
            sp = stats([i for i in items if i["own"]["item_pole"] == "POSITIVE"], m, rng)
            sn = stats([i for i in items if i["own"]["item_pole"] == "NEGATIVE"], m, rng)
            f = lambda x: f"{x[0]:.3f}" if x else "–"  # noqa: E731
            print(f"| {m} | {s[0]:.3f} | [{s[1]:.2f}, {s[2]:.2f}] | {s[3]:.2f} | {f(sp)} | {f(sn)} | {s[4]} |")


if __name__ == "__main__":
    main()
