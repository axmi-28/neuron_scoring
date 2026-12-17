"""Matching eval for output-side (logit_fit) scoring of STEERING labels (and, for comparison, ACTIVATION labels).

For each label: P(yes) that the label fits its own pole's top promoted tokens vs. K other neurons' labels
on the same tokens (the "rank labels for this neuron" use case).

usage: python scripts/run_output.py --judge qwen3-4b-it --k 4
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
from nscore.models import resolve  # noqa: E402
from nscore.scorers.output import p_yes  # noqa: E402


def labels(rows):
    out = []
    for r in rows:
        for e in r["explanations"]:
            pole, aspect = e["pole"], e["aspect"]
            if e["typeName"] == "np_min-act-logits":
                pole, aspect = "NEGATIVE", "ACTIVATION"
            if pole not in ("POSITIVE", "NEGATIVE", "BOTH") or aspect not in ("STEERING", "ACTIVATION"):
                continue
            out.append({"layer": r["layer"], "index": r["index"], "pole": pole, "aspect": aspect, "type": e["typeName"], "text": e["description"], "pos": r["pos_str"] or [], "neg": r["neg_str"] or []})
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--judge", default="qwen3-4b-it")
    ap.add_argument("--k", type=int, default=4)
    ap.add_argument("--n", type=int, default=80)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    path = resolve(args.judge)
    rows = [json.loads(l) for l in open(ROOT / "data" / "neurons.jsonl")]
    labs = labels(rows)
    rng = random.Random(args.seed)
    rng.shuffle(labs)
    out = (ROOT / "results" / f"output_{args.judge}.jsonl").open("w")
    t0 = time.time()
    for n, lab in enumerate(labs[: args.n]):
        poles = ["POSITIVE", "NEGATIVE"] if lab["pole"] == "BOTH" else [lab["pole"]]
        same_aspect = [o for o in labs if o["aspect"] == lab["aspect"] and (o["layer"], o["index"]) != (lab["layer"], lab["index"])]
        others = rng.sample(same_aspect, args.k)

        def s(text):
            return max(p_yes(path, text, lab["pos"] if p == "POSITIVE" else lab["neg"]) for p in poles)

        own = s(lab["text"])
        oth = [s(o["text"]) for o in others]
        # wrong-pole: the same label against the opposite pole's tokens
        wrong = p_yes(path, lab["text"], lab["neg"] if lab["pole"] == "POSITIVE" else lab["pos"]) if lab["pole"] != "BOTH" else None
        out.write(json.dumps({**{k: lab[k] for k in ("layer", "index", "pole", "aspect", "type", "text")}, "own": own, "others": oth, "wrong_pole": wrong}) + "\n")
        out.flush()
        print(f"[{n + 1}] {time.time() - t0:.0f}s {lab['aspect']} {lab['text'][:40]} own={own:.2f} others={np.round(oth, 2).tolist()}", file=sys.stderr)


if __name__ == "__main__":
    main()
