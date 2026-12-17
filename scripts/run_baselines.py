"""Trivial-label floors and a gaming check, on the matching items (own labels).

- token_list:   "the tokens A, B, C, ..." built from the peak tokens of the EXPLAINER examples (top 1-12, disjoint
                from the scored top 13-24). No LLM. A label that cannot beat this adds nothing over the token
                list Neuronpedia already shows -> a natural per-neuron floor.
- kitchen_sink: own label + "; also " + two unrelated labels. A scorer that rewards stuffing should prefer it;
                a precision-aware one should not.

usage: python scripts/run_baselines.py --sim qwen3-4b-it [--summarize results/baselines_qwen3-4b-it.jsonl]
"""

import argparse
import json
import random
import sys
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from nscore.examples import explainer_set, scoring_set  # noqa: E402
from nscore.metrics import sim_metrics  # noqa: E402
from nscore.models import resolve  # noqa: E402
from nscore.scorers.simulation import example_metrics, simulate, simulate_examples  # noqa: E402
from scripts.run_matching import cached_sim, items_from  # noqa: E402


def token_list_label(L, I, pole, k=8):
    c = Counter()
    for e in explainer_set("qwen3-8b", L, I, pole):
        p = e.meta.get("peak", int(np.argmax(e.acts)))
        t = e.tokens[p].strip()
        if t:
            c[t] += 1
    return "the tokens " + ", ".join(f'"{t}"' for t, _ in c.most_common(k))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sim", default="qwen3-4b-it")
    ap.add_argument("--n-items", type=int, default=40)
    ap.add_argument("--mode", default="token", choices=["token", "exl"])
    args = ap.parse_args()
    mp = resolve(args.sim)
    rows = [json.loads(l) for l in open(ROOT / "data" / "neurons.jsonl")]
    items = items_from(rows)
    rng = random.Random(0)
    rng.shuffle(items)
    pool = items_from(rows)
    out = (ROOT / "results" / f"baselines_{args.sim}{'_exl' if args.mode == 'exl' else ''}.jsonl").open("w")
    for n, it in enumerate(items[: args.n_items]):
        L, I = it["layer"], it["index"]
        pole = "POSITIVE" if it["pole"] == "BOTH" else it["pole"]
        others = [o["text"] for o in random.Random(n).sample([o for o in pool if (o["layer"], o["index"]) != (L, I)], 2)]
        exs = scoring_set("qwen3-8b", L, I, pole)
        if not exs or not [e for e in exs if e.source == "top"]:
            continue
        labels = {"own": it["text"], "token_list": token_list_label(L, I, pole), "kitchen_sink": it["text"] + "; also " + "; also ".join(others)}
        res = {}
        for kind, text in labels.items():
            if args.mode == "exl":
                key = {"sim": args.sim, "text": text, "n": [L, I, pole], "set": "v1", "mode": "exl"}
                m = example_metrics(cached_sim(key, lambda: simulate_examples(text, exs, mp)))
                res[kind] = {"text": text, "sim_corr": m["exl_corr"], "token_auprc": m["exl_auprc"], "exl_auroc": m["exl_auroc"]}
            else:
                key = {"sim": args.sim, "fs": 1, "text": text, "n": [L, I, pole], "set": "v1"}
                m = sim_metrics(cached_sim(key, lambda: simulate(text, exs, mp)))
                res[kind] = {"text": text, "sim_corr": m["sim_corr"], "token_auprc": m["token_auprc"]}
        out.write(json.dumps({"item": n, "layer": L, "index": I, "pole": pole, "type": it["type"], **res}) + "\n")
        out.flush()
        print(f"[{n + 1}] own {res['own']['sim_corr']:.3f} tok {res['token_list']['sim_corr']:.3f} sink {res['kitchen_sink']['sim_corr']:.3f} | {labels['token_list'][:70]}", file=sys.stderr)


def summarize(path):
    rows = [json.loads(l) for l in open(path)]
    print("(for *_exl files: sim_corr = exl_corr, token_auprc = exl_auprc)")
    for m in ["sim_corr", "token_auprc"]:
        own = np.array([r["own"][m] for r in rows])
        for b in ["token_list", "kitchen_sink"]:
            v = np.array([r[b][m] for r in rows])
            print(f"{m:12s} own > {b:12s}: {np.mean(own > v):.3f}  (mean own {own.mean():.3f} vs {v.mean():.3f}, n={len(rows)})")


if __name__ == "__main__":
    if len(sys.argv) > 2 and sys.argv[1] == "--summarize":
        summarize(sys.argv[2])
    else:
        main()
