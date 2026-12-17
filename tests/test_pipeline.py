"""rank_neuron with stubbed models: routing, dead neurons, z floor, per-pole tiers (no GPU, no network)."""

import numpy as np

import nscore.pipeline as pl
from nscore.data import Example
from nscore.scorers.simulation import SimOutput

RNG = np.random.default_rng(0)
TRUE = [np.where(RNG.random(20) < 0.3, RNG.random(20) * 10, 0.0) for _ in range(40)]
QUALITY = {"wine terms": 0.9, "wine": 0.85, "food": 0.3, "null a": 0.0, "null b": 0.05, "null c": 0.02}


def fake_sim(text, exs, path, **kw):
    q = QUALITY.get(text, 0.0)
    noise = np.random.default_rng(abs(hash(text)) % 2**32)
    return SimOutput(expected=[q * t + noise.random(20) for t in TRUE], p_fire=[np.zeros(20)] * 40, true=TRUE, sources=["top"] * 10 + ["band"] * 30, n_prompt_tokens=0, seconds=0, mass=1)


def fake_exl(text, exs, path, **kw):
    q = QUALITY.get(text, 0.0)
    noise = np.random.default_rng(abs(hash(text)) % 2**32 + 1)
    return SimOutput(expected=[np.array([q * t.max() + noise.random() * 3]) for t in TRUE], p_fire=[np.zeros(1)] * 40, true=TRUE, sources=["top"] * 10 + ["band"] * 30, n_prompt_tokens=0, seconds=0, mass=1)


def setup(monkeypatch, dead=False):
    rec = {"top": [] if dead else [1], "bottom": [] if dead else [1], "logits": {"pos": [[0, "Bordeaux", 1.0]], "neg": [[0, "x", 1.0]]}}
    monkeypatch.setattr(pl, "fetch_dashboard", lambda *a: rec)
    monkeypatch.setattr(pl, "scoring_set", lambda *a, **k: [Example(["a"], [0.0], "top")])
    monkeypatch.setattr(pl, "simulate", fake_sim)
    monkeypatch.setattr(pl, "simulate_examples", fake_exl)
    monkeypatch.setattr(pl, "p_yes", lambda path, label, toks: 0.99 if "wine" in label else 0.0)


EXPL = [
    {"description": "wine terms", "typeName": "neuron-lens", "pole": "POSITIVE", "aspect": "ACTIVATION"},
    {"description": "wine", "typeName": "np_max-act-logits", "pole": None, "aspect": None},
    {"description": "food", "typeName": "modelmapper", "pole": "POSITIVE", "aspect": "ACTIVATION"},
    {"description": "wine steering", "typeName": "neuron-personas", "pole": "POSITIVE", "aspect": "STEERING"},
]


def test_rank_orders_routes_and_floors(monkeypatch):
    setup(monkeypatch)
    out = pl.rank_neuron("m", 0, 0, EXPL, "sim", "judge", ["null a", "null b", "null c"], mode="both")
    act = [r for r in out if r.aspect == "ACTIVATION"]
    assert [r.description for r in act][-1] == "food"  # worst ACTIVATION label last
    assert act[0].tier == 0 and act[-1].tier >= 1  # food is confidently worse
    st = [r for r in out if r.aspect == "STEERING"][0]
    assert st.pole == "POSITIVE" and st.z < 100  # std floor keeps z finite when all nulls give P(yes)=0
    assert {"token_auprc", "exl_auprc"} <= set(act[0].metrics)


def test_dead_neuron_is_flagged(monkeypatch):
    setup(monkeypatch, dead=True)
    out = pl.rank_neuron("m", 0, 0, EXPL, "sim", "judge", ["null a", "null b"], mode="exl")
    assert all(r.status == "dead" and np.isnan(r.z) for r in out)
