"""Run nscore.pipeline.rank_neuron on a few sample neurons with live Neuronpedia explanations.
usage: python scripts/demo_pipeline.py --sim qwen3-4b-it 9/10358 24/2665 31/4954"""

import argparse
import json
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from nscore.models import resolve  # noqa: E402
from nscore.pipeline import rank_neuron  # noqa: E402
from scripts.run_matching import cached_sim, items_from  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--sim", default="qwen3-4b-it")
ap.add_argument("--judge", default="qwen3-4b-it")
ap.add_argument("--n-null", type=int, default=3)
ap.add_argument("--mode", default="both", choices=["token", "exl", "both"])
ap.add_argument("neurons", nargs="+")
args = ap.parse_args()
rows = {(r["layer"], r["index"]): r for r in (json.loads(l) for l in open(ROOT / "data" / "neurons.jsonl"))}
pool = items_from(rows.values())
lines = [f"# `nscore.pipeline.rank_neuron` demo ({args.sim}, mode {args.mode}, {args.n_null} null labels)\n",
         "tier: labels in the same tier are statistically tied (paired bootstrap < 0.9); z: vs. other neurons' labels.\n"]
for spec in args.neurons:
    L, I = map(int, spec.split("/"))
    rng = random.Random(L * 100000 + I)
    nulls = [o["text"] for o in rng.sample([o for o in pool if (o["layer"], o["index"]) != (L, I)], args.n_null)]
    ranked = rank_neuron("qwen3-8b", L, I, rows[(L, I)]["explanations"], resolve(args.sim), resolve(args.judge), nulls,
                         cache=lambda key, fn: cached_sim({**key, "sim": args.sim}, fn), mode=args.mode)
    lines += [f"\n## qwen3-8b {L}/{I}\n", "| tier | aspect | pole | source | explanation | raw | z | pct | status |", "|---|---|---|---|---|---|---|---|---|"]
    for r in ranked:
        d = r.description.replace("|", "/").replace("\n", " ")[:100]
        lines.append(f"| {r.tier} | {r.aspect} | {r.pole} | {r.source} | {d} | {r.raw:.3f} | {r.z:.2f} | {r.pct:.2f} | {r.status} |")
    print(f"done {spec}", file=sys.stderr)
(ROOT / "results" / f"pipeline_demo_{args.mode}.md").write_text("\n".join(lines) + "\n")
print("\n".join(lines))
