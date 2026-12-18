"""One entry point: score and sort every explanation of one neuron (the "sort by best" product view).

    rank_neuron("qwen3-8b", 9, 10358, explanations, sim_path, judge_path, null_texts)

Per explanation (dicts with description / typeName / pole / aspect, as from /api/feature):
  - routing: STEERING -> logit_fit on the pole's promoted tokens; ACTIVATION -> simulation (token-level and/or
    example-level, see `mode`) on the pole-oriented, held-out, stratified dashboard examples; BOTH (or no pole)
    -> scored on each pole, better pole kept;
    np_min-act-logits -> NEGATIVE / ACTIVATION; dead neuron (gate never opens) -> status "dead", no score.
  - calibration: z and percentile vs. a per-neuron-pole null of `null_texts` (labels written for other
    neurons), scored with the same scorer. Nulls are label-independent, so they are computed once per
    neuron-pole and shared by all its labels (cache them).
  - tiers: within each (aspect, pole) list, labels sorted by z; a new tier starts only when the previous label
    is confidently better (ACTIVATION: paired bootstrap over examples >= `tie_conf`, on the example-level
    correlation when available; STEERING: P(yes) higher by >= 0.1).
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from nscore.data import fetch_dashboard, neuron_status
from nscore.examples import scoring_set
from nscore.metrics import label_diagnostics, paired_bootstrap, sim_metrics
from nscore.scorers.output import p_yes
from nscore.scorers.simulation import example_metrics, simulate, simulate_examples


STD_FLOOR = {"logit_fit": 0.05, "token_auprc": 0.02, "exl_auprc": 0.02}


@dataclass
class Ranked:
    description: str
    source: str
    aspect: str
    pole: str | None
    status: str  # ok | dead | unscored
    raw: float = float("nan")
    z: float = float("nan")
    pct: float = float("nan")
    tier: int = 0
    metrics: dict = field(default_factory=dict)


def _route(e: dict) -> tuple[str, list[str]]:
    t, pole, aspect = e.get("typeName"), e.get("pole"), e.get("aspect")
    if t == "np_min-act-logits":
        return "ACTIVATION", ["NEGATIVE"]
    if t in ("np_max-act-logits", "oai_token-act-pair"):
        return "ACTIVATION", [pole] if pole in ("POSITIVE", "NEGATIVE") else ["POSITIVE"]
    aspect = aspect or "ACTIVATION"
    poles = ["POSITIVE", "NEGATIVE"] if pole in (None, "BOTH") else [pole]
    return aspect, poles


def rank_neuron(model: str, layer: int, index: int, explanations: list[dict], sim_path: str, judge_path: str, null_texts: list[str], tie_conf: float = 0.9, cache=None, mode: str = "both") -> list[Ranked]:
    """`cache(key: dict, fn)` memoizes simulations (e.g. scripts.run_matching.cached_sim); default none.
    mode (ACTIVATION labels):
      "token": token-level simulation, score = token_auprc (lexical precision; needs prompt logprobs)
      "exl":   one rating per example, score = exl_auprc (concept coverage; ~4x cheaper, API-friendly)
      "both":  mean of the two z-scores vs. the null (recommended: complementary biases, RESULTS §11-12)
    `raw` holds the first metric's raw value; all raw values are in `metrics`."""
    cache = cache or (lambda key, fn: fn())
    rec = fetch_dashboard(model, layer, index)
    dead = neuron_status(rec) == "dead"
    logits = rec.get("logits", {})
    # dashboard logits: [[token_id, token_str, logit], ...] per pole (same lists as Neuronpedia's pos_str/neg_str)
    toks = {"POSITIVE": [x[1] for x in logits.get("pos", [])], "NEGATIVE": [x[1] for x in logits.get("neg", [])]}
    sims: dict[tuple[str, str, str], object] = {}
    kinds = {"token": ["token"], "exl": ["exl"], "both": ["token", "exl"]}[mode]

    def sim(text: str, pole: str, kind: str):
        k = (text, pole, kind)
        if k not in sims:
            exs = scoring_set(model, layer, index, pole)
            if kind == "exl":
                sims[k] = cache({"sim": sim_path, "text": text, "n": [layer, index, pole], "set": "v1", "mode": "exl"}, lambda: simulate_examples(text, exs, sim_path))
            else:
                sims[k] = cache({"sim": sim_path, "fs": 1, "text": text, "n": [layer, index, pole], "set": "v1"}, lambda: simulate(text, exs, sim_path))
        return sims[k]

    def scores(aspect: str, text: str, pole: str) -> dict[str, float]:
        if aspect == "STEERING":
            return {"logit_fit": p_yes(judge_path, text, toks[pole]) if toks[pole] else float("nan")}
        out = {}
        if "token" in kinds:
            out["token_auprc"] = sim_metrics(sim(text, pole, "token"))["token_auprc"]
        if "exl" in kinds:
            out["exl_auprc"] = example_metrics(sim(text, pole, "exl"))["exl_auprc"]
        return out

    null_cache: dict[tuple[str, str], dict[str, np.ndarray]] = {}

    def null(aspect: str, pole: str) -> dict[str, np.ndarray]:
        if (aspect, pole) not in null_cache:
            ns = [scores(aspect, t, pole) for t in null_texts]
            null_cache[(aspect, pole)] = {m: np.array([n[m] for n in ns]) for m in ns[0]}
        return null_cache[(aspect, pole)]

    out: list[Ranked] = []
    for e in explanations:
        aspect, poles = _route(e)
        r = Ranked(e["description"], e.get("typeName", ""), aspect, None, "ok")
        if dead:
            r.status = "dead"
            out.append(r)
            continue
        best = None
        for p in poles:
            sc = scores(aspect, e["description"], p)
            nl = null(aspect, p)
            # std floor: with 3 nulls the std can be ~0 (e.g. P(yes) = 0.00 for every unrelated label), which
            # would blow z up; floor it at a fixed fraction of the metric's [0, 1] range.
            zs = [(sc[m] - nl[m].mean()) / max(float(nl[m].std()), STD_FLOOR.get(m, 0.02)) for m in sc]
            pcts = [float(np.mean(sc[m] > nl[m]) + 0.5 * np.mean(sc[m] == nl[m])) for m in sc]
            z = float(np.mean(zs))
            if best is None or z > best[2]:
                best = (p, next(iter(sc.values())), z, float(np.mean(pcts)), sc)
        r.pole, r.raw, r.z, r.pct, r.metrics = best
        if aspect == "ACTIVATION" and not np.isnan(r.raw):
            r.metrics = {**r.metrics, **label_diagnostics(sim(e["description"], r.pole, "exl") if "exl" in kinds else None,
                                                          sim(e["description"], r.pole, "token") if "token" in kinds else None)}
        if np.isnan(r.raw):
            r.status = "unscored"
        out.append(r)

    # tiers within each (aspect, pole): poles are different features, so they are listed separately
    for aspect in ("ACTIVATION", "STEERING"):
        for pole in ("POSITIVE", "NEGATIVE"):
            group = sorted([r for r in out if r.aspect == aspect and r.pole == pole and r.status == "ok"], key=lambda r: -r.z)
            _tiers(group, aspect, sim, kinds, tie_conf)
    pole_order = {"POSITIVE": 0, "NEGATIVE": 1, None: 2}
    return sorted(out, key=lambda r: (r.status != "ok", r.aspect, pole_order[r.pole], r.tier, -r.z if not np.isnan(r.z) else 0))


def _tiers(group, aspect, sim, kinds, tie_conf):
    """Start a new tier only when the previous label is confidently better: paired bootstrap >= tie_conf for
    ACTIVATION labels (same examples), |Δ P(yes)| >= 0.1 for STEERING labels (one forward pass, no resampling)."""
    tier = 0
    for prev, cur in zip(group, group[1:]):
        if aspect == "ACTIVATION":
            kb = kinds[-1]  # cheapest simulation available; both kinds share the examples
            better = paired_bootstrap(sim(prev.description, prev.pole, kb), sim(cur.description, cur.pole, kb), 300) >= tie_conf
        else:
            better = prev.raw - cur.raw >= 0.1
        if better:
            tier += 1
        cur.tier = tier
