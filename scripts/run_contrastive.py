"""Meta-evaluation of the Tier-2 contrastive generation scorer on the sanity items:
own vs. broader / narrower / paraphrase / another neuron's label, each scored by generating minimal pairs
from the label and running them through Qwen3-8B.

usage: python scripts/run_contrastive.py --gen qwen3-4b-it --n-items 20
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
from nscore.data import dashboard_examples, fetch_dashboard  # noqa: E402
from nscore.models import resolve  # noqa: E402
from nscore.scorers.contrastive import generate_texts, score_texts  # noqa: E402
from nscore.subject import Subject  # noqa: E402
from scripts.run_matching import items_from  # noqa: E402

METRICS = ["hit_rate", "fpr", "f1", "auroc", "peak_ratio"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gen", default="qwen3-4b-it")
    ap.add_argument("--n-items", type=int, default=20)
    ap.add_argument("--k", type=int, default=8)
    ap.add_argument("--mode", default="pairs")
    ap.add_argument("--summarize", default=None)
    args = ap.parse_args()
    if args.summarize:
        return summarize(args.summarize)
    gen = resolve(args.gen)
    subj = Subject(resolve("qwen3-8b-8bit"))
    rows = [json.loads(l) for l in open(ROOT / "data" / "neurons.jsonl")]
    pool = items_from(rows)
    by_id = {it["id"]: it for it in pool}
    variants = [v for v in (json.loads(l) for l in open(ROOT / "data" / "variants.jsonl")) if by_id[v["id"]]["pole"] in ("POSITIVE", "NEGATIVE")]
    rng = random.Random(1)
    out_path = ROOT / "results" / f"contrastive_{args.gen}_{args.mode}.jsonl"
    f = out_path.open("w")
    t0 = time.time()
    for n, v in enumerate(variants[: args.n_items]):
        it = by_id[v["id"]]
        rec = fetch_dashboard("qwen3-8b", it["layer"], it["index"])
        typical = float(np.median([e.max_act for e in dashboard_examples("qwen3-8b", rec, it["pole"])["top"]]))
        other = rng.choice([o for o in pool if (o["layer"], o["index"]) != (it["layer"], it["index"])])
        row = {"id": v["id"], "pole": it["pole"], "text": v["text"]}
        for kind, text in [("own", v["text"]), ("paraphrase", v["paraphrase"]), ("broader", v["broader"]), ("narrower", v["narrower"]), ("other", other["text"])]:
            tx = generate_texts(text, gen, k=args.k, mode=args.mode)
            r = score_texts(subj, it["layer"], it["index"], it["pole"], tx, typical)
            row[kind] = {m: getattr(r, m) for m in METRICS} | {"label": text, "n_pos": r.n_pos, "texts": tx, "peaks": r.peaks}
        f.write(json.dumps(row) + "\n")
        f.flush()
        print(f"[{n + 1}] {time.time() - t0:.0f}s {v['text'][:50]} own f1={row['own']['f1']:.2f} auroc={row['own']['auroc']:.2f}", file=sys.stderr)


def summarize(path):
    recs = [json.loads(l) for l in open(path)]
    print(f"\n## {path} ({len(recs)} labels)\n")
    print("| metric | mean own | own > broader | own > narrower | own > other | |own − paraphrase| |")
    print("|---|---|---|---|---|---|")
    for m in METRICS:
        def frac(kind, sign=1):
            vals = [(sign * r["own"][m], sign * r[kind][m]) for r in recs if not (np.isnan(r["own"][m]) or np.isnan(r[kind][m]))]
            return f"{np.mean([1 if a > b else 0.5 if a == b else 0 for a, b in vals]):.2f}" if vals else "–"

        sign = -1 if m == "fpr" else 1  # lower FPR is better
        own = np.nanmean([r["own"][m] for r in recs])
        para = np.nanmean([abs(r["own"][m] - r["paraphrase"][m]) for r in recs])
        print(f"| {m}{' (lower better)' if sign < 0 else ''} | {own:.3f} | {frac('broader', sign)} | {frac('narrower', sign)} | {frac('other', sign)} | {para:.3f} |")


if __name__ == "__main__":
    main()
