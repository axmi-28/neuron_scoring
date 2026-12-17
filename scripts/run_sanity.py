"""Meta-evaluation 2 ("sanity"): does a scorer penalize too-broad, too-narrow and wrong-pole labels,
and keep paraphrases stable?

For each explanation in data/variants.jsonl we score: own, broader, narrower, paraphrase (on the label's
pole), and own on the OPPOSITE pole. Proposed protocol and legacy protocol share the simulator.

usage: python scripts/run_sanity.py --sim qwen3-1.7b
       python scripts/run_sanity.py --summarize results/sanity_qwen3-1.7b.jsonl
"""

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from nscore.examples import scoring_set, scoring_set_aug  # noqa: E402
from nscore.legacy import legacy_metrics, legacy_set  # noqa: E402
from nscore.metrics import sim_metrics  # noqa: E402
from nscore.models import resolve  # noqa: E402
from nscore.scorers.simulation import example_metrics, simulate, simulate_examples  # noqa: E402
from scripts.run_matching import cached_sim, items_from  # noqa: E402

METRICS = ["exl_corr", "exl_auprc", "exl_auroc", "sim_corr", "token_auprc", "ex_corr", "ex_auprc", "ex_auroc", "legacy_bacc", "legacy_auroc"]
OPP = {"POSITIVE": "NEGATIVE", "NEGATIVE": "POSITIVE"}


SET = "v1"
PH = "unknown"
MODE = "token"


def score(model_path, sim, fs, text, it, pole, legacy_type):
    if SET == "aug":
        exs = scoring_set_aug("qwen3-8b", it["layer"], it["index"], pole)
    else:
        exs = scoring_set("qwen3-8b", it["layer"], it["index"], pole)
    if MODE == "exl":
        key = {"sim": sim, "text": text, "n": [it["layer"], it["index"], pole], "set": SET, "mode": "exl"}
        return example_metrics(cached_sim(key, lambda: simulate_examples(text, exs, model_path)))
    ph = {} if PH == "unknown" else {"ph": PH}
    key = {"sim": sim, "fs": fs, "text": text, "n": [it["layer"], it["index"], pole], "set": SET, **ph}
    m = sim_metrics(cached_sim(key, lambda: simulate(text, exs, model_path, fewshot=bool(fs), placeholder=PH)))
    if legacy_type is not None:
        lex = legacy_set("qwen3-8b", it["layer"], it["index"], legacy_type)
        lkey = {"sim": sim, "fs": fs, "text": text, "n": [it["layer"], it["index"], legacy_type == "np_min-act-logits"], "set": "legacy", **ph}
        m.update(legacy_metrics(cached_sim(lkey, lambda: simulate(text, lex, model_path, fewshot=bool(fs), placeholder=PH))))
    return m


def run(args):
    model_path = resolve(args.sim)
    rows = [json.loads(l) for l in open(ROOT / "data" / "neurons.jsonl")]
    by_id = {it["id"]: it for it in items_from(rows)}
    variants = [json.loads(l) for l in open(ROOT / "data" / "variants.jsonl")]
    global SET, PH, MODE
    SET = args.set
    PH = args.placeholder
    MODE = args.mode


    out = ROOT / "results" / f"sanity_{args.sim}{'' if SET == 'v1' else '_' + SET}{'' if PH == 'unknown' else '_ph-' + PH}{'_exl' if MODE == 'exl' else ''}.jsonl"
    f = out.open("w")
    t0 = time.time()
    for n, v in enumerate(variants):
        it = by_id[v["id"]]
        if it["pole"] == "BOTH":
            continue
        rec = {"id": v["id"], "pole": it["pole"], "type": it["type"], "text": v["text"]}
        for kind in ("own", "broader", "narrower", "paraphrase"):
            text = v["text"] if kind == "own" else v[kind]
            rec[kind] = score(model_path, args.sim, args.fewshot, text, it, it["pole"], it["type"] if SET == "v1" and MODE == "token" else None)
        rec["wrong_pole"] = score(model_path, args.sim, args.fewshot, v["text"], it, OPP[it["pole"]], None)
        f.write(json.dumps(rec) + "\n")
        f.flush()
        print(f"[{n + 1}/{len(variants)}] {time.time() - t0:.0f}s {v['text'][:50]}", file=sys.stderr)


def summarize(path):
    recs = [json.loads(l) for l in open(path)]
    print(f"\n## {path} ({len(recs)} explanations)\n")
    print("Fraction of explanations where own label scores strictly higher than the variant (ties = 1/2). Paraphrase: mean |own − paraphrase| relative to |own − broader|.\n")
    print("| metric | > broader | > narrower | > wrong pole | paraphrase gap / broad gap |")
    print("|---|---|---|---|---|")
    for m in METRICS:
        def frac(kind):
            vals = [(r["own"].get(m), r[kind].get(m)) for r in recs if r[kind].get(m) is not None and r["own"].get(m) is not None]
            vals = [(a, b) for a, b in vals if not (np.isnan(a) or np.isnan(b))]
            if not vals:
                return "–"
            return f"{np.mean([1 if a > b else 0.5 if a == b else 0 for a, b in vals]):.2f}"

        if not any(m in r["own"] for r in recs):
            continue
        para = [abs(r["own"][m] - r["paraphrase"][m]) for r in recs if m in r["paraphrase"] and m in r["own"] and not np.isnan(r["paraphrase"][m]) and not np.isnan(r["own"][m])]
        broad = [abs(r["own"][m] - r["broader"][m]) for r in recs if m in r["broader"] and m in r["own"] and not np.isnan(r["broader"][m]) and not np.isnan(r["own"][m])]
        ratio = f"{np.mean(para) / np.mean(broad):.2f}" if para and broad and np.mean(broad) > 0 else "–"
        wp = frac("wrong_pole") if not m.startswith("legacy") else "n/a (pole ignored)"
        print(f"| {m} | {frac('broader')} | {frac('narrower')} | {wp} | {ratio} |")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--sim", default="qwen3-1.7b")
    ap.add_argument("--fewshot", type=int, default=1)
    ap.add_argument("--summarize", nargs="*")
    ap.add_argument("--set", default="v1", help="v1 (dashboard) or aug (dashboard + augmented)")
    ap.add_argument("--placeholder", default="unknown")
    ap.add_argument("--mode", default="token", choices=["token", "exl"])
    a = ap.parse_args()
    if a.summarize:
        for p in a.summarize:
            summarize(p)
    else:
        run(a)
