"""A faithful replica of the *example selection and metric* of Neuronpedia's current scorers, so that
the protocol can be compared with the proposed one while holding the judge LLM fixed.

webapp `selectScoringActivations` + `markNearZeroAsNonActivating` (neuronpedia @0110f6a):
  - examples: dashboard top/bottom/band examples, deduplicated, sorted by maxValue
  - sign flipped ONLY when the explanation type is `np_min-act-logits` (pole field ignored)
  - positives: top 20 with maxValue > 0, each rescaled to its own max of 10
  - negatives: examples whose every |value| < 1% of the neuron's max |activation| (up to 5),
    plus the fixed decoy texts (nscore/legacy_decoys.json, copied from autointerp-scorer-recall-json.ts)
  - value: balanced accuracy of yes/no predictions (detection / fuzz / jev_*)
"""

from __future__ import annotations

import json
from pathlib import Path

from nscore.data import Example, fetch_dashboard, vocab

DECOYS = json.loads((Path(__file__).parent / "legacy_decoys.json").read_text())


def legacy_set(model: str, layer: int, index: int, explanation_type: str) -> list[Example]:
    rec = fetch_dashboard(model, layer, index)
    voc = vocab(model)
    sign = -1.0 if explanation_type == "np_min-act-logits" else 1.0
    allex = rec["top"] + rec["bottom"] + [e for b in rec["bands"] for e in b["examples"]]
    lim = 0.01 * max(abs(rec["stats"]["max"]), abs(rec["stats"]["min"]))
    seen, rows = set(), []
    for e in allex:
        key = tuple(e["tokens"])
        if key in seen:
            continue
        seen.add(key)
        acts = [sign * (a or 0.0) for a in e["acts"]]
        if all(abs(a) < lim for a in acts):
            acts = [0.0] * len(acts)
        toks = [voc[t] for t in e["tokens"]]
        rows.append(Example(toks, acts, "x", max(acts), {"peak": e["pos"] - e["start"]}))
    rows.sort(key=lambda x: -x.max_act)
    pos = [r for r in rows[:20] if r.max_act > 0]
    for r in pos:
        r.source = "top"
    zero = [r for r in rows if r.max_act == 0][:5]
    for r in zero:
        r.source = "zero"
        r.meta["peak"] = len(r.tokens) // 2
    decoys = [Example(d["tokens"], [0.0] * len(d["tokens"]), "decoy", 0.0, {"peak": len(d["tokens"]) // 2}) for d in DECOYS]
    return pos + zero + decoys


def legacy_metrics(sim, p_threshold: float = 0.5) -> dict:
    import numpy as np

    from nscore.metrics import auroc, balanced_accuracy

    pred_p = np.array([p.max() for p in sim.p_fire])
    truth = np.array([s == "top" for s in sim.sources])
    return {
        "legacy_bacc": balanced_accuracy(pred_p > p_threshold, truth),
        "legacy_auroc": auroc(pred_p, truth),
        "legacy_n_neg": int((~truth).sum()),
    }
