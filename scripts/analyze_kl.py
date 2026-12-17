"""Agreement of cheap scores with the KL-recovery reference (results/kl_*.jsonl).

For each item (one neuron-pole, 6 candidate labels: own, paraphrase, broader, narrower, 2 unrelated) we compute
the within-item Spearman correlation between a cheap metric and KL lift (recovery rescaled between the
uninformed constant reader and the perfect-reader ceiling), then average over items.
Cheap metrics: token-level ones stored in the KL rows, plus example-level (`exl_*`) ones from the simulation
cache when present (scripts/run_sanity.py --mode exl / run_matching.py --mode exl fill it).

Caveat: KL recovery patches in the token-level simulator's own predictions, so token-level metrics share a
method with the reference; the example-level metrics do not.

usage: python scripts/analyze_kl.py results/kl_qwen3-4b-it.jsonl qwen3-4b-it
"""

import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from nscore.scorers.simulation import example_metrics  # noqa: E402
from scripts.analyze_budget import load_sim  # noqa: E402

TOKEN = ["sim_corr", "token_auprc", "ex_corr", "ex_auprc", "ex_auroc"]
EXL = ["exl_corr", "exl_auprc", "exl_auroc"]


def main(path, sim):
    rows = [json.loads(l) for l in open(path)]
    for r in rows:
        s = load_sim({"sim": sim, "text": r["text"], "n": [r["layer"], r["index"], r["pole"]], "set": "v1", "mode": "exl"})
        if s is not None:
            r.update({k: v for k, v in example_metrics(s).items() if k in EXL})
    items = defaultdict(list)
    for r in rows:
        items[r["item"]].append(r)
    print(f"## {path}: {len(items)} items, {len(rows)} labels\n")
    # same label subset for every metric: only labels that have every metric (so token vs exl is a fair comparison)
    common = {k: [r for r in rs if all(r.get(m) is not None for m in TOKEN + EXL)] for k, rs in items.items()}
    for target in ["kl_lift", "kl_recovery"]:
        print(f"Within-item Spearman with {target} (mean over items; n = items with >= 4 labels scored):\n")
        print("| metric | mean ρ | n |")
        print("|---|---|---|")
        for m in TOKEN + EXL:
            rhos = []
            for rs in common.values():
                pts = [(r.get(m), r.get(target)) for r in rs if r.get(m) is not None and r.get(target) is not None]
                pts = [(a, b) for a, b in pts if not (np.isnan(a) or np.isnan(b))]
                if len(pts) >= 4 and len({a for a, _ in pts}) > 1 and len({b for _, b in pts}) > 1:
                    rhos.append(spearmanr(*zip(*pts)).statistic)
            if rhos:
                print(f"| {m} | {np.mean(rhos):.3f} | {len(rhos)} |")
        print()
    print("Pairwise agreement: fraction of label pairs (within item, |Δ KL lift| > 0.05) ordered the same way as KL lift:\n")
    print("| metric | agreement | pairs |")
    print("|---|---|---|")
    for m in TOKEN + EXL:
        agree = []
        for rs in common.values():
            for a in range(len(rs)):
                for b in range(a + 1, len(rs)):
                    dk = rs[a]["kl_lift"] - rs[b]["kl_lift"]
                    dm = rs[a][m] - rs[b][m]
                    if abs(dk) > 0.05 and not np.isnan(dm) and dm != 0:
                        agree.append(np.sign(dk) == np.sign(dm))
        if agree:
            print(f"| {m} | {np.mean(agree):.3f} | {len(agree)} |")
    print()
    by_kind = defaultdict(list)
    for r in rows:
        by_kind[r["kind"]].append(r)
    print("| kind | KL lift | KL recovery | sim_corr | exl_auroc |")
    print("|---|---|---|---|---|")
    for k, rs in by_kind.items():
        f = lambda m: np.nanmean([r[m] for r in rs if r.get(m) is not None]) if any(r.get(m) is not None for r in rs) else float("nan")
        print(f"| {k} | {f('kl_lift'):.3f} | {f('kl_recovery'):.3f} | {f('sim_corr'):.3f} | {f('exl_auroc'):.3f} |")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
