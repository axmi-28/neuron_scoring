"""Fetch Neuronpedia neuron dashboards and explanations, with a local cache.

Neuron dashboards (Qwen3-8B, Qwen3.5-4B, Gemma 4, Llama 3.3 70B, ...) are public files at
https://dashboards.neuronpedia.org/v2/<model>/ (format documented in the neuronpedia repo,
apps/webapp/lib/utils/neuron-dashboards.ts). One neuron = one gzip member, located through
layer_XX.idx (uint64 little-endian byte offsets). Each record has:
  stats, quantiles, top/bottom examples (24 each), quantile `bands` (5 examples each), logits.
Every example is a 64-token window with per-token activations (`acts`, None where unknown).

Explanations come from the public feature API: GET /api/feature/<model>/<layer>/<index>.
Each explanation carries `pole` (POSITIVE / NEGATIVE / BOTH / None) and `aspect`
(ACTIVATION / STEERING / None), which matter for scoring: a NEGATIVE-pole label must be scored
against the bottom of the distribution, and a STEERING label against the neuron's output effect.
"""

from __future__ import annotations

import gzip
import json
import os
import struct
import subprocess
import time
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

DASH = "https://dashboards.neuronpedia.org/v2"
API = "https://www.neuronpedia.org/api"
CACHE = Path(os.environ.get("NSCORE_CACHE", Path(__file__).resolve().parent.parent / "data" / "cache"))


def _curl(url: str, rng: tuple[int, int] | None = None) -> bytes:
    # The dashboard CDN rejects python-urllib's default client, so go through curl.
    cmd = ["curl", "-sfL", "--retry", "3", url]
    if rng is not None:
        cmd[1:1] = ["-H", f"Range: bytes={rng[0]}-{rng[1]}"]
    out = subprocess.run(cmd, capture_output=True, check=True)
    return out.stdout


def _cached(path: Path, fetch) -> bytes:
    if path.exists():
        return path.read_bytes()
    path.parent.mkdir(parents=True, exist_ok=True)
    data = fetch()
    path.write_bytes(data)
    return data


@lru_cache(maxsize=64)
def _layer_offsets(model: str, layer: int) -> tuple[int, ...]:
    raw = _cached(CACHE / model / f"layer_{layer:02d}.idx", lambda: _curl(f"{DASH}/{model}/neurons/layer_{layer:02d}.idx"))
    return struct.unpack(f"<{len(raw) // 8}Q", raw)


@lru_cache(maxsize=4)
def vocab(model: str) -> list[str]:
    raw = _cached(CACHE / model / "vocab.json", lambda: _curl(f"{DASH}/{model}/corpus/vocab.json"))
    return json.loads(raw)


def n_neurons(model: str, layer: int) -> int:
    return len(_layer_offsets(model, layer)) - 1


def fetch_dashboard(model: str, layer: int, neuron: int) -> dict:
    path = CACHE / model / "neurons" / f"{layer}_{neuron}.json"
    if path.exists():
        return json.loads(path.read_text())
    offs = _layer_offsets(model, layer)
    raw = _curl(f"{DASH}/{model}/neurons/layer_{layer:02d}.json.gz", (offs[neuron], offs[neuron + 1] - 1))
    rec = json.loads(gzip.decompress(raw))
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(rec))
    return rec


def fetch_feature(model: str, layer: int, neuron: int, sleep: float = 0.5) -> dict:
    path = CACHE / model / "features" / f"{layer}_{neuron}.json"
    if path.exists():
        return json.loads(path.read_text())
    raw = _curl(f"{API}/feature/{model}/{layer}/{neuron}")
    time.sleep(sleep)
    feat = json.loads(raw)
    keep = {k: feat.get(k) for k in ("modelId", "layer", "index", "pos_str", "pos_values", "neg_str", "neg_values", "maxActApprox")}
    keep["explanations"] = [
        {k: e.get(k) for k in ("id", "description", "typeName", "pole", "aspect", "explanationModelName", "steerStrength", "metadata")}
        for e in feat.get("explanations", [])
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(keep))
    return keep


# --------------------------------------------------------------------------------------------
# Examples
# --------------------------------------------------------------------------------------------


@dataclass
class Example:
    tokens: list[str]
    acts: list[float]  # per-token activation, already sign-flipped for a NEGATIVE pole
    source: str  # "top", "bottom", "band:0.99-0.999", "generated:pos", ...
    max_act: float = 0.0
    meta: dict = field(default_factory=dict)

    @property
    def text(self) -> str:
        return "".join(self.tokens)


def _decode(tok_ids: list[int], voc: list[str]) -> list[str]:
    return [voc[t] if 0 <= t < len(voc) else f"<{t}>" for t in tok_ids]


def neuron_status(rec: dict) -> str:
    """'ok', or 'dead' when the gate never opens on the dashboard corpus (no top/bottom examples, only
    gate-closed "echo" examples with activations ~1e-3 of a live neuron). 4/110 random Qwen3-8B neurons are
    dead and 2 of those 4 carry external labels; a scorer should flag them instead of ranking noise."""
    if not rec.get("top") and not rec.get("bottom"):
        return "dead"
    return "ok"


def dashboard_examples(model: str, rec: dict, pole: str = "POSITIVE", echo_fallback: bool = False) -> dict[str, list[Example]]:
    """Return examples grouped by origin, oriented so that the explained pole is positive.

    For pole NEGATIVE the activations are negated, so the neuron's "bottom" examples become the
    top of the distribution being explained and the high-quantile bands become the far tail.
    echo_fallback: for dead neurons (see neuron_status) use the gate-closed echo_top/echo_bottom examples as
    top/anti (marked meta["echo"]=True), so labels written from echo examples can still be checked.
    """
    voc = vocab(model)
    sign = -1.0 if pole == "NEGATIVE" else 1.0

    def mk(e: dict, source: str) -> Example:
        acts = [sign * (a if a is not None else 0.0) for a in e["acts"]]
        return Example(
            tokens=_decode(e["tokens"], voc),
            acts=acts,
            source=source,
            max_act=max(acts) if acts else 0.0,
            meta={"ids": e["tokens"], "doc": e.get("doc"), "pos": e.get("pos"), "start": e.get("start"), "peak": e.get("pos", 0) - e.get("start", 0)},
        )

    out: dict[str, list[Example]] = {}
    top_key, bot_key = ("top", "bottom") if sign > 0 else ("bottom", "top")
    tops, bots = rec[top_key], rec[bot_key]
    if echo_fallback and not tops and not bots:
        tops, bots = rec.get("echo_" + top_key, []), rec.get("echo_" + bot_key, [])
    out["top"] = [mk(e, "top") for e in tops]
    out["anti"] = [mk(e, "anti") for e in bots]  # opposite pole: should NOT match the label
    if tops is not rec[top_key]:
        for e in out["top"] + out["anti"]:
            e.meta["echo"] = True
    for b in rec["bands"]:
        lo_q, hi_q = (b["q_lo"], b["q_hi"]) if sign > 0 else (1 - b["q_hi"], 1 - b["q_lo"])
        name = f"band:{lo_q:g}-{hi_q:g}"
        out[name] = [mk(e, name) for e in b["examples"]]
    return out


def pole_threshold(rec: dict, pole: str = "POSITIVE", q: float = 0.999) -> float:
    """Activation value (in the oriented sign) above which a token counts as 'firing'.

    Neurons are dense, so "activation > 0" (what the current scorers use) is meaningless. We take
    a high quantile of the neuron's own token distribution as the firing threshold.
    """
    qs, vs = rec["quantiles"]["q"], rec["quantiles"]["v"]
    if pole == "NEGATIVE":
        qs = [1 - x for x in qs][::-1]
        vs = [-v for v in vs][::-1]
    # piecewise-linear interpolation in q
    for (q0, v0), (q1, v1) in zip(zip(qs, vs), zip(qs[1:], vs[1:])):
        if q0 <= q <= q1:
            return v0 + (v1 - v0) * (q - q0) / (q1 - q0)
    return vs[-1] if q > qs[-1] else vs[0]
