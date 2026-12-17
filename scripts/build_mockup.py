"""Collect data for the dashboard mockup page (mockup/data.json): for a few neurons, the public dashboard
evidence (top / bottom examples, logits), the explanations as Neuronpedia lists them, and how the proposed
pipeline would score and arrange them (tiers per aspect x pole, z, held-out breakdown of the best label).

usage: python scripts/build_mockup.py 9/10358 31/4954 24/2665 10/2848 12/7434 9/2857 18/7807 2/7503
"""

import json
import random
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from nscore.data import dashboard_examples, fetch_dashboard, fetch_feature, neuron_status  # noqa: E402
from nscore.examples import scoring_set  # noqa: E402
from nscore.models import resolve  # noqa: E402
from nscore.pipeline import rank_neuron  # noqa: E402
from nscore.scorers.simulation import simulate_examples  # noqa: E402
from scripts.run_matching import cached_sim, items_from  # noqa: E402

SIM = "qwen3-4b-it"


def crop(e, before=14, after=6):
    a = np.asarray(e.acts)
    p = int(np.argmax(a))
    lo, hi = max(0, p - before), min(len(a), p + after + 1)
    return {"t": e.tokens[lo:hi], "a": [round(float(x), 3) for x in a[lo:hi]], "max": round(float(a[p]), 3)}


def main(specs):
    rows = {(r["layer"], r["index"]): r for r in (json.loads(l) for l in open(ROOT / "data" / "neurons.jsonl"))}
    pool = items_from(rows.values())
    out = []
    for spec in specs:
        L, I = map(int, spec.split("/"))
        rec = fetch_dashboard("qwen3-8b", L, I)
        feat = fetch_feature("qwen3-8b", L, I)
        st = rec["stats"]
        n = {"layer": L, "index": I, "status": neuron_status(rec),
             "stats": {k: st.get(k) for k in ("max", "min", "frac_gate_open")},
             "logits": {"pos": [x[1] for x in rec["logits"].get("pos", [])[:10]], "neg": [x[1] for x in rec["logits"].get("neg", [])[:10]]},
             "top": [], "bottom": [],
             "explanations": [{"description": e["description"], "source": e["typeName"], "pole": e.get("pole"), "aspect": e.get("aspect"),
                               "confidence": (e.get("metadata") or {}).get("confidence")} for e in feat.get("explanations", [])]}
        if n["status"] == "ok":
            pos = dashboard_examples("qwen3-8b", rec, "POSITIVE")
            n["top"] = [crop(e) for e in pos["top"][:6]]
            n["bottom"] = [crop(e) for e in dashboard_examples("qwen3-8b", rec, "NEGATIVE")["top"][:6]]
            for e in n["bottom"]:
                e["a"] = [-x for x in e["a"]]
                e["max"] = -e["max"]
        rng = random.Random(L * 100000 + I)
        nulls = [o["text"] for o in rng.sample([o for o in pool if (o["layer"], o["index"]) != (L, I)], 3)]
        ranked = rank_neuron("qwen3-8b", L, I, rows[(L, I)]["explanations"], resolve(SIM), resolve(SIM), nulls,
                             cache=lambda key, fn: cached_sim({**key, "sim": SIM}, fn), mode="both")
        n["ours"] = [{"description": r.description, "source": r.source, "aspect": r.aspect, "pole": r.pole, "status": r.status,
                      "tier": r.tier, "z": None if np.isnan(r.z) else round(r.z, 2), "pct": None if np.isnan(r.pct) else round(r.pct, 2),
                      "metrics": {k: round(float(v), 3) for k, v in r.metrics.items()}} for r in ranked]
        n["nulls"] = nulls
        # held-out breakdown for the best ACTIVATION label of each pole
        n["breakdown"] = {}
        for pole in ("POSITIVE", "NEGATIVE"):
            best = [r for r in ranked if r.aspect == "ACTIVATION" and r.pole == pole and r.status == "ok"]
            if not best:
                continue
            b = best[0]
            exs = scoring_set("qwen3-8b", L, I, pole)
            s = cached_sim({"sim": SIM, "text": b.description, "n": [L, I, pole], "set": "v1", "mode": "exl"}, lambda: simulate_examples(b.description, exs, resolve(SIM)))
            typical = float(np.median([e.max_act for e in exs if e.source == "top"]))
            items = []
            for e, ev in zip(exs, s.expected):
                c = crop(e, 10, 4)
                c.update({"src": e.source.split(":")[0], "pred": round(float(ev[0]), 2), "true": round(float(np.clip(9 * max(e.max_act, 0) / typical, 0, 9)), 2)})
                items.append(c)
            # a readable subset: 4 top, 4 bands spread over strength, 2 anti
            tops = [x for x in items if x["src"] == "top"][:4]
            bands = sorted([x for x in items if x["src"] == "band"], key=lambda x: -x["true"])
            bands = [bands[i] for i in np.linspace(0, len(bands) - 1, 5).astype(int)] if bands else []
            anti = [x for x in items if x["src"] == "anti"][:2]
            n["breakdown"][pole] = {"label": b.description, "examples": tops + bands + anti,
                                    "all": [{"pred": x["pred"], "true": x["true"], "src": x["src"]} for x in items]}
        out.append(n)
        print("done", spec, file=sys.stderr)
    p = ROOT / "mockup" / "data.json"
    p.parent.mkdir(exist_ok=True)
    p.write_text(json.dumps(out, ensure_ascii=False))
    print(p, p.stat().st_size, file=sys.stderr)


if __name__ == "__main__":
    main(sys.argv[1:])
