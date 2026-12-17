"""Sample Qwen3-8B neurons, fetch their dashboards + explanations, write data/neurons.jsonl.

Each line: {model, layer, index, explanations: [...], stats, n_examples_by_source}
Dashboards / features are cached under data/cache/ (gitignored); the jsonl is small and committed.

usage: python scripts/build_dataset.py [--n 100] [--seed 0]
"""

import argparse
import json
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from nscore.data import fetch_dashboard, fetch_feature, n_neurons  # noqa: E402

# Neurons that Neuronpedia's own import script uses as samples (many sources each).
SAMPLES = [(9, 10358), (9, 2857), (24, 2665), (2, 4516), (11, 7554), (10, 2848), (31, 4954), (22, 8897), (12, 7434), (10, 534)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="qwen3-8b")
    ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--layers", default="2-33")
    ap.add_argument("--out", default="data/neurons.jsonl")
    args = ap.parse_args()
    lo, hi = map(int, args.layers.split("-"))
    rng = random.Random(args.seed)
    picks = [(l, i, "sample") for l, i in SAMPLES]
    while len(picks) < args.n + len(SAMPLES):
        layer = rng.randint(lo, hi)
        picks.append((layer, rng.randrange(n_neurons(args.model, layer)), "random"))

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w") as f:
        for k, (layer, idx, why) in enumerate(picks):
            try:
                feat = fetch_feature(args.model, layer, idx)
                rec = fetch_dashboard(args.model, layer, idx)
            except Exception as e:  # noqa: BLE001
                print("skip", layer, idx, e, file=sys.stderr)
                continue
            row = {
                "model": args.model,
                "layer": layer,
                "index": idx,
                "why": why,
                "stats": rec["stats"],
                "explanations": feat["explanations"],
                "pos_str": feat.get("pos_str"),
                "neg_str": feat.get("neg_str"),
            }
            f.write(json.dumps(row) + "\n")
            print(k, layer, idx, len(feat["explanations"]), file=sys.stderr)


if __name__ == "__main__":
    main()
