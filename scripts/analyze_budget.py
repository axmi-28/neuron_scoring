"""Cost/accuracy trade-off and reliability, from cached simulations (no GPU needed).

For each matching item we re-score own + distractor labels using random subsets of the scoring set:
  - n examples (stratified: keep the same top/band/anti proportions) -> matching win rate vs. n
  - split-half reliability: correlation, across all (label, neuron-pole) pairs, of sim_corr computed on two
    disjoint halves of the examples
  - composition ablation: which parts of the scoring set matter (top only / bands only / no anti)

usage: python scripts/analyze_budget.py results/matching_qwen3-1.7b.jsonl qwen3-1.7b
"""

import json
import sys
import warnings

warnings.filterwarnings("ignore")
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from nscore.metrics import auprc, firing_threshold, pearson  # noqa: E402
from scripts.run_matching import SIM_CACHE  # noqa: E402

import hashlib  # noqa: E402
import pickle  # noqa: E402


def load_sim(key):
    h = hashlib.sha1(json.dumps(key, sort_keys=True).encode()).hexdigest()[:16]
    p = SIM_CACHE / f"{h}.pkl"
    return pickle.loads(p.read_bytes()) if p.exists() else None


def corr_on(sim, idx, thr):
    ev = np.concatenate([sim.expected[i] for i in idx])
    tr = np.clip(np.concatenate([sim.true[i] for i in idx]), 0, None)
    return pearson(ev, tr), auprc(ev, tr >= thr)


def main():
    path, sim_name = sys.argv[1], sys.argv[2]
    ph = {"ph": sys.argv[3]} if len(sys.argv) > 3 else {}
    rows = [json.loads(l) for l in open(path)]
    items = defaultdict(list)
    for r in rows:
        key = {"sim": sim_name, "fs": 1, "text": r["text"], "n": [r["layer"], r["index"], r["scored_pole"]], "set": "v1", **ph}
        s = load_sim(key)
        if s is not None:
            items[r["item"]].append((r["kind"], s))
    rng = np.random.default_rng(0)

    def win_rate(select, metric=0, reps=5):
        ws = []
        for _ in range(reps):
            for cands in items.values():
                own = [s for k, s in cands if k == "own"]
                oth = [s for k, s in cands if k != "own"]
                if not own or not oth:
                    continue
                own = own[0]
                idx = select(own)
                if not idx:
                    continue
                thr = firing_threshold(own.true, own.sources)
                o = corr_on(own, idx, thr)[metric]
                xs = [x for x in (corr_on(s, idx, thr)[metric] for s in oth) if not np.isnan(x)]
                if np.isnan(o) or not xs:
                    continue  # no firing tokens in this subset: metric undefined
                ws.append(np.mean([1 if o > x else 0.5 if o == x else 0 for x in xs]))
        return float(np.mean(ws)), len(ws)

    def stratified(n):
        def sel(s):
            groups = defaultdict(list)
            for i, src in enumerate(s.sources):
                groups["top" if src == "top" else "anti" if src == "anti" else "band"].append(i)
            tot = len(s.sources)
            out = []
            for g, ids in groups.items():
                k = max(1, round(n * len(ids) / tot))
                out += list(rng.choice(ids, min(k, len(ids)), replace=False))
            return out
        return sel

    print(f"\n## Budget / composition ({path}, {len(items)} items)\n")
    print("| scoring set | examples | ~prompt tokens | win (sim_corr) | win (token_auprc) |")
    print("|---|---|---|---|---|")
    any_sim = next(iter(items.values()))[0][1]
    tok_per_ex = any_sim.n_prompt_tokens / len(any_sim.sources)
    for n in (8, 16, 24, 36, 53):
        w, _ = win_rate(stratified(n), 0)
        w2, _ = win_rate(stratified(n), 1)
        print(f"| stratified | {n} | {int(n * tok_per_ex)} | {w:.3f} | {w2:.3f} |")
    comps = {
        "top only (ranks 13-24)": lambda s: [i for i, x in enumerate(s.sources) if x == "top"],
        "bands only": lambda s: [i for i, x in enumerate(s.sources) if x.startswith("band:")],
        "top + bands (no anti)": lambda s: [i for i, x in enumerate(s.sources) if x != "anti"],
        "full (top + bands + anti)": lambda s: list(range(len(s.sources))),
    }
    for name, sel in comps.items():
        w, _ = win_rate(sel, 0, reps=1)
        w2, _ = win_rate(sel, 1, reps=1)
        print(f"| {name} | – | – | {w:.3f} | {w2:.3f} |")

    # split-half reliability across all (label, neuron-pole) pairs
    a, b = [], []
    for cands in items.values():
        for _, s in cands:
            idx = rng.permutation(len(s.sources))
            h1, h2 = list(idx[::2]), list(idx[1::2])
            thr = firing_threshold(s.true, s.sources)
            a.append(corr_on(s, h1, thr)[0])
            b.append(corr_on(s, h2, thr)[0])
    print(f"\nSplit-half reliability of sim_corr (Pearson across {len(a)} label-neuron pairs): {pearson(a, b):.3f}; "
          f"Spearman-Brown full-length: {2 * pearson(a, b) / (1 + pearson(a, b)):.3f}")


if __name__ == "__main__":
    main()
