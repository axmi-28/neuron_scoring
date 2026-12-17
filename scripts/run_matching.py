"""Meta-evaluation 1 ("matching"): does a scorer rank a neuron's own explanation above explanations of
other neurons, on that neuron's evidence?  This is the "sort the 10 explanations" use case with a known
answer: the own label should beat labels written for unrelated neurons.

For each (neuron, pole, ACTIVATION explanation) item we simulate the own explanation and K random
explanations of other neurons, under two protocols with the same simulator LLM:
  - proposed: pole-oriented stratified scoring set (nscore/examples.py) -> sim_corr, token_auprc, ...
  - legacy:   Neuronpedia's current example selection + balanced accuracy (nscore/legacy.py)
Writes one jsonl row per (item, candidate explanation).

usage: python scripts/run_matching.py --sim qwen3-1.7b --n-items 40 --k 4
"""

import argparse
import hashlib
import json
import pickle
import random
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from nscore.examples import scoring_set  # noqa: E402
from nscore.legacy import legacy_metrics, legacy_set  # noqa: E402
from nscore.metrics import sim_metrics  # noqa: E402
from nscore.models import resolve  # noqa: E402
from nscore.scorers.simulation import example_metrics, simulate, simulate_examples  # noqa: E402

SIM_CACHE = ROOT / "data" / "cache" / "sim"


def cached_sim(key: dict, fn):
    h = hashlib.sha1(json.dumps(key, sort_keys=True).encode()).hexdigest()[:16]
    p = SIM_CACHE / f"{h}.pkl"
    if p.exists():
        return pickle.loads(p.read_bytes())
    out = fn()
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_bytes(pickle.dumps(out))
    return out


def items_from(rows):
    items = []
    for r in rows:
        for e in r["explanations"]:
            t, pole, aspect = e["typeName"], e["pole"], e["aspect"]
            if t == "np_min-act-logits":
                pole, aspect = "NEGATIVE", "ACTIVATION"
            elif t in ("np_max-act-logits", "oai_token-act-pair"):
                pole, aspect = pole or "POSITIVE", "ACTIVATION"
            if aspect != "ACTIVATION" or pole not in ("POSITIVE", "NEGATIVE", "BOTH"):
                continue
            items.append({"layer": r["layer"], "index": r["index"], "pole": pole, "type": t, "text": e["description"], "id": e["id"]})
    return items


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sim", default="qwen3-1.7b")
    ap.add_argument("--n-items", type=int, default=40)
    ap.add_argument("--k", type=int, default=4)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--fewshot", type=int, default=1)
    ap.add_argument("--placeholder", default="unknown")
    ap.add_argument("--no-legacy", action="store_true")
    ap.add_argument("--mode", default="token", choices=["token", "exl"], help="exl = one rating per example (cheap)")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    model_path = resolve(args.sim)
    rows = [json.loads(l) for l in open(ROOT / "data" / "neurons.jsonl")]
    items = items_from(rows)
    rng = random.Random(args.seed)
    rng.shuffle(items)
    items = items[: args.n_items]
    pool = items_from(rows)
    tag = ("" if args.placeholder == "unknown" else f"_ph-{args.placeholder}") + ("_exl" if args.mode == "exl" else "")
    if args.mode == "exl":
        args.no_legacy = True
    out = Path(args.out or ROOT / "results" / f"matching_{args.sim}{tag}.jsonl")
    ph = {} if args.placeholder == "unknown" else {"ph": args.placeholder}
    out.parent.mkdir(parents=True, exist_ok=True)
    f = out.open("w")
    t0 = time.time()
    for n, it in enumerate(items):
        others = [o for o in pool if (o["layer"], o["index"]) != (it["layer"], it["index"])]
        cands = [("own", it)] + [("other", o) for o in rng.sample(others, args.k)]
        poles = ["POSITIVE", "NEGATIVE"] if it["pole"] == "BOTH" else [it["pole"]]
        for kind, c in cands:
            best = None
            for pole in poles:
                exs = scoring_set("qwen3-8b", it["layer"], it["index"], pole)
                if args.mode == "exl":
                    key = {"sim": args.sim, "text": c["text"], "n": [it["layer"], it["index"], pole], "set": "v1", "mode": "exl"}
                    m = example_metrics(cached_sim(key, lambda: simulate_examples(c["text"], exs, model_path)))
                    m["sim_corr"] = m["exl_corr"]
                else:
                    key = {"sim": args.sim, "fs": args.fewshot, "text": c["text"], "n": [it["layer"], it["index"], pole], "set": "v1", **ph}
                    s = cached_sim(key, lambda: simulate(c["text"], exs, model_path, fewshot=bool(args.fewshot), placeholder=args.placeholder))
                    m = sim_metrics(s)
                if best is None or m["sim_corr"] > best["sim_corr"]:
                    best = {**m, "scored_pole": pole}
            # legacy protocol ignores the pole field (only np_min flips)
            if args.no_legacy:
                row = {"item": n, "kind": kind, "layer": it["layer"], "index": it["index"], "item_pole": it["pole"], "item_type": it["type"], "cand_type": c["type"], "text": c["text"], **best}
                f.write(json.dumps(row) + "\n")
                f.flush()
                continue
            lex = legacy_set("qwen3-8b", it["layer"], it["index"], it["type"])
            lkey = {"sim": args.sim, "fs": args.fewshot, "text": c["text"], "n": [it["layer"], it["index"], it["type"] == "np_min-act-logits"], "set": "legacy"}
            ls = cached_sim(lkey, lambda: simulate(c["text"], lex, model_path, fewshot=bool(args.fewshot)))
            best.update(legacy_metrics(ls))
            row = {"item": n, "kind": kind, "layer": it["layer"], "index": it["index"], "item_pole": it["pole"], "item_type": it["type"], "cand_type": c["type"], "text": c["text"], **best}
            f.write(json.dumps(row) + "\n")
            f.flush()
        print(f"[{n + 1}/{len(items)}] {time.time() - t0:.0f}s  {it['type']} {it['pole']} {it['text'][:60]}", file=sys.stderr)


if __name__ == "__main__":
    main()
