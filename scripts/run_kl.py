"""Meta-evaluation 3 ("agreement"): do the cheap scores agree with the KL-recovery reference?

For each sanity item (data/variants.jsonl) we take 6 candidate labels for its neuron-pole: own,
paraphrase, broader, narrower and 2 labels of other neurons. For every candidate we compute
  - KL recovery (Tier 3: simulated activations patched into Qwen3-8B, share of zero-ablation damage restored)
  - the cheap Tier-1 metrics on the stratified set (sim_corr, token_auprc, ...)
and then report the within-item Spearman correlation between each cheap metric and KL recovery.

usage: python scripts/run_kl.py --sim qwen3-1.7b --n-items 15
"""

import argparse
import json
import random
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from nscore.data import dashboard_examples, fetch_dashboard  # noqa: E402
from nscore.examples import scoring_set  # noqa: E402
from nscore.metrics import sim_metrics  # noqa: E402
from nscore.models import resolve  # noqa: E402
from nscore.scorers.simulation import simulate  # noqa: E402
from nscore.scorers.substitution import kl_recovery  # noqa: E402
from nscore.subject import Subject  # noqa: E402
from scripts.run_matching import cached_sim, items_from  # noqa: E402


def passages_for(rec, pole):
    g = dashboard_examples("qwen3-8b", rec, pole)
    top_peak = g["top"][0].max_act
    high = []
    for k, v in g.items():
        if k.startswith("band:") and sorted(e.max_act for e in v)[len(v) // 2] > 0.1 * top_peak:
            high += v
    return g["top"][:12], g["top"][12:24] + high


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sim", default="qwen3-1.7b")
    ap.add_argument("--n-items", type=int, default=15)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--placeholder", default="unknown")
    args = ap.parse_args()
    sim_path = resolve(args.sim)
    subj = Subject(resolve("qwen3-8b-8bit"))
    rows = [json.loads(l) for l in open(ROOT / "data" / "neurons.jsonl")]
    pool = items_from(rows)
    by_id = {it["id"]: it for it in pool}
    variants = [json.loads(l) for l in open(ROOT / "data" / "variants.jsonl")]
    rng = random.Random(args.seed)
    variants = [v for v in variants if by_id[v["id"]]["pole"] in ("POSITIVE", "NEGATIVE")]
    rng.shuffle(variants)
    out = (ROOT / "results" / f"kl_{args.sim}{'' if args.placeholder == 'unknown' else '_ph-' + args.placeholder}.jsonl").open("w")
    t0 = time.time()
    for n, v in enumerate(variants[: args.n_items]):
        it = by_id[v["id"]]
        rec = fetch_dashboard("qwen3-8b", it["layer"], it["index"])
        calib, passages = passages_for(rec, it["pole"])
        others = rng.sample([o for o in pool if (o["layer"], o["index"]) != (it["layer"], it["index"])], 2)
        cands = [("own", v["text"]), ("paraphrase", v["paraphrase"]), ("broader", v["broader"]), ("narrower", v["narrower"]), ("other1", others[0]["text"]), ("other2", others[1]["text"])]
        exs = scoring_set("qwen3-8b", it["layer"], it["index"], it["pole"])
        for kind, text in cands:
            ph = {} if args.placeholder == "unknown" else {"ph": args.placeholder}
            key = {"sim": args.sim, "fs": 1, "text": text, "n": [it["layer"], it["index"], it["pole"]], "set": "v1", **ph}
            m = sim_metrics(cached_sim(key, lambda: simulate(text, exs, sim_path, placeholder=args.placeholder)))
            r = kl_recovery(subj, it["layer"], it["index"], it["pole"], text, calib, passages, sim_path, {"placeholder": args.placeholder})
            out.write(json.dumps({"item": n, "kind": kind, "layer": it["layer"], "index": it["index"], "pole": it["pole"], "text": text, "kl_recovery": r.recovery, "kl_ceiling": r.ceiling, "kl_uninformed": r.uninformed, "kl_of_ceiling": r.recovery_of_ceiling, "kl_lift": r.lift, "damage_zero": r.damage_zero, "n_passages": r.n_passages, **m}) + "\n")
            out.flush()
        print(f"[{n + 1}] {time.time() - t0:.0f}s {v['text'][:60]}", file=sys.stderr)


if __name__ == "__main__":
    main()
