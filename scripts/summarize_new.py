"""Summaries for the false-gloss, random-offset and steering-token runs (markdown to stdout).

usage: python scripts/summarize_new.py [--sim qwen3-4b-it]
"""

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent


def frac(pairs):
    pairs = [(a, b) for a, b in pairs if a is not None and b is not None and not (np.isnan(a) or np.isnan(b))]
    return np.mean([1 if a > b else 0.5 if a == b else 0 for a, b in pairs]), len(pairs)


def gloss(sim):
    p = ROOT / "results" / f"gloss_{sim}.jsonl"
    if not p.exists():
        return
    recs = [json.loads(l) for l in open(p)]
    print(f"\n## False gloss: right words, wrong meaning ({len(recs)} labels)\n")
    print("Fraction of labels where the own label scores above its false gloss (chance 0.5), and the median gap.\n")
    print("| metric | own > false gloss | median own − false |")
    print("|---|---|---|")
    for m in ("sim_corr", "token_auprc", "detection", "localization", "loc_corr", "exl_auprc", "exl_corr"):
        f, n = frac([(r["own"].get(m), r["false_gloss"].get(m)) for r in recs])
        gap = np.nanmedian([r["own"][m] - r["false_gloss"][m] for r in recs if m in r["own"]])
        print(f"| `{m}` | {f:.2f} (n={n}) | {gap:+.3f} |")


def offset(sim):
    p = ROOT / "results" / f"offset_{sim}.jsonl"
    if not p.exists():
        return
    rows = [json.loads(l) for l in open(p)]
    by = defaultdict(list)
    for r in rows:
        by[r["item"]].append(r)
    print(f"\n## Random-offset windows ({len(by)} items, own + 2 labels of other neurons)\n")
    print("Each example re-cropped to 33 tokens with the sampled peak at a random position. Centred = the original crops (peak 24 tokens in).\n")
    print("| metric | own > other, centred | own > other, random offset | own label median, centred → offset | explanation-free rule, centred → offset |")
    print("|---|---|---|---|---|")
    for m in ("sim_corr", "token_auprc", "detection", "localization"):
        wc, wo, lc, lo, rc, ro = [], [], [], [], [], []
        for g in by.values():
            own = [r for r in g if r["kind"] == "own"]
            if not own:
                continue
            own = own[0]
            for o in g:
                if o["kind"] == "own":
                    continue
                if own["centred"] and o["centred"]:
                    wc.append((own["centred"][m], o["centred"][m]))
                wo.append((own["offset"][m], o["offset"][m]))
            if own["centred"]:
                lc.append(own["centred"][m])
            lo.append(own["offset"][m])
            ro.append(own["centre_rule"][m])
        fc, _ = frac(wc)
        fo, n = frac(wo)
        print(f"| `{m}` | {fc:.2f} | {fo:.2f} (n={n}) | {np.nanmedian(lc):.2f} → {np.nanmedian(lo):.2f} | see §2 → {np.nanmedian(ro):.2f} (window centre) |")


def steer(judge):
    p = ROOT / "results" / f"steer_tokens_{judge}.jsonl"
    if not p.exists():
        return
    recs = [json.loads(l) for l in open(p)]
    print(f"\n## Steering-token evidence ({len(recs)} labels; judge {judge})\n")
    print("Own label vs. 4 labels of other neurons (same aspect) on the same token list; win rate (chance 0.5), top-1 (chance 0.2), and own > same label on the opposite pole's tokens.\n")
    print("| labels | evidence | own > other | top-1 | own > wrong pole |")
    print("|---|---|---|---|---|")
    for aspect in ("STEERING", "ACTIVATION"):
        sub = [r for r in recs if r["aspect"] == aspect]
        for ev, name in (("lens", "logit-lens tokens (today's pos_str / neg_str)"), ("steer", "tokens the steered model writes"), ("both", "both lists")):
            w, _ = frac([(r[ev]["own"], o) for r in sub for o in r[ev]["others"]])
            top = np.mean([r[ev]["own"] > max(r[ev]["others"]) for r in sub])
            wp, n = frac([(r[ev]["own"], r[ev]["wrong_pole"]) for r in sub if r[ev]["wrong_pole"] is not None])
            print(f"| {aspect.lower()} ({len(sub)}) | {name} | {w:.2f} | {top:.2f} | {wp:.2f} (n={n}) |")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--sim", default="qwen3-4b-it")
    a = ap.parse_args()
    print(f"# New controls ({a.sim})")
    gloss(a.sim)
    offset(a.sim)
    steer(a.sim)
