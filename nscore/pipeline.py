"""One entry point: score and sort every explanation of one neuron (the "sort by best" product view).

    rank_neuron("qwen3-8b", 9, 10358, explanations, sim_path, judge_path, null_texts)

Per explanation (dicts with description / typeName / pole / aspect, as from /api/feature):
  - routing: STEERING -> logit_fit on the pole's promoted tokens; ACTIVATION -> token-level simulation on the
    pole-oriented, held-out, stratified dashboard examples; BOTH -> scored on each pole, better pole kept;
    np_min-act-logits -> NEGATIVE / ACTIVATION; dead neuron (gate never opens) -> status "dead", no score.
  - calibration: z and percentile vs. a per-neuron-pole null of `null_texts` (labels written for other
    neurons), scored with the same scorer. Nulls are label-independent, so they are computed once per
    neuron-pole and shared by all its labels (cache them).
  - tiers: within each aspect, labels sorted by z; a new tier starts only when the paired bootstrap says the
    previous label beats this one with >= `tie_conf` confidence (ACTIVATION labels on the same pole).
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from nscore.data import fetch_dashboard, neuron_status
from nscore.examples import scoring_set
from nscore.metrics import paired_bootstrap, sim_metrics
from nscore.scorers.output import p_yes
from nscore.scorers.simulation import example_metrics, simulate, simulate_examples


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
        return "ACTIVATION", [pole or "POSITIVE"] if pole in ("POSITIVE", "NEGATIVE") else ["POSITIVE"]
    aspect = aspect or "ACTIVATION"
    poles = ["POSITIVE", "NEGATIVE"] if pole in (None, "BOTH") else [pole]
    return aspect, poles


def rank_neuron(model: str, layer: int, index: int, explanations: list[dict], sim_path: str, judge_path: str, null_texts: list[str], tie_conf: float = 0.9, cache=None, mode: str = "token") -> list[Ranked]:
    """`cache(key: dict, fn)` memoizes simulations (e.g. scripts.run_matching.cached_sim); default none.
    mode: "token" (token-level simulation, score = sim_corr) or "exl" (one rating per example, score = exl_corr;
    ~4x cheaper and API-friendly)."""
    cache = cache or (lambda key, fn: fn())
    rec = fetch_dashboard(model, layer, index)
    dead = neuron_status(rec) == "dead"
    logits = rec.get("logits", {})
    # dashboard logits: [[token_id, token_str, logit], ...] per pole (same lists as Neuronpedia's pos_str/neg_str)
    toks = {"POSITIVE": [x[1] for x in logits.get("pos", [])], "NEGATIVE": [x[1] for x in logits.get("neg", [])]}
    sims: dict[tuple[str, str], object] = {}

    def sim(text: str, pole: str):
        k = (text, pole)
        if k not in sims:
            exs = scoring_set(model, layer, index, pole)
            if mode == "exl":
                sims[k] = cache({"sim": sim_path, "text": text, "n": [layer, index, pole], "set": "v1", "mode": "exl"}, lambda: simulate_examples(text, exs, sim_path))
            else:
                sims[k] = cache({"sim": sim_path, "fs": 1, "text": text, "n": [layer, index, pole], "set": "v1"}, lambda: simulate(text, exs, sim_path))
        return sims[k]

    def score(aspect: str, text: str, pole: str) -> float:
        if aspect == "STEERING":
            return p_yes(judge_path, text, toks[pole]) if toks[pole] else float("nan")
        if mode == "exl":
            return example_metrics(sim(text, pole))["exl_corr"]
        return sim_metrics(sim(text, pole))["sim_corr"]

    null_cache: dict[tuple[str, str], np.ndarray] = {}

    def null(aspect: str, pole: str) -> np.ndarray:
        if (aspect, pole) not in null_cache:
            null_cache[(aspect, pole)] = np.array([score(aspect, t, pole) for t in null_texts])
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
            raw = score(aspect, e["description"], p)
            nl = null(aspect, p)
            z = (raw - nl.mean()) / (nl.std() + 1e-3)
            if best is None or z > best[2]:
                best = (p, raw, z, float(np.mean(raw > nl) + 0.5 * np.mean(raw == nl)))
        r.pole, r.raw, r.z, r.pct = best
        if np.isnan(r.raw):
            r.status = "unscored"
        out.append(r)

    for aspect in ("ACTIVATION", "STEERING"):
        group = sorted([r for r in out if r.aspect == aspect and r.status == "ok"], key=lambda r: -r.z)
        tier = 0
        for prev, cur in zip(group, group[1:]):
            same_pole_sim = aspect == "ACTIVATION" and prev.pole == cur.pole
            conf = paired_bootstrap(sim(prev.description, prev.pole), sim(cur.description, cur.pole), 300) if same_pole_sim else 1.0
            if conf >= tie_conf:
                tier += 1
            cur.tier = tier
    return sorted(out, key=lambda r: (r.status != "ok", r.aspect, r.tier, -r.z if not np.isnan(r.z) else 0))
