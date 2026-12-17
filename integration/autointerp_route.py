"""Sketch of `POST /v1/score/simulation-logprob` for neuronpedia/apps/autointerp.

Drop-in shape: pydantic wire models in the style of `neuronpedia_autointerp/schemas/score.py`, a route
function in the style of `routes/score/*.py`. The webapp sends the dashboard examples it already loads
(`getActivationsForFeature`) plus the explanation's `pole`; the server orients, stratifies, crops,
simulates with a local model that exposes prompt logprobs, and returns the score + per-token breakdown.

This file is not imported by the nscore package; it documents the integration contract and runs as-is
with `uvicorn integration.autointerp_route:app` on a machine with the simulator model.
"""

from __future__ import annotations

from enum import Enum

import numpy as np
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from nscore.data import Example
from nscore.metrics import sim_metrics
from nscore.scorers.simulation import simulate, window


class Pole(str, Enum):
    POSITIVE = "POSITIVE"
    NEGATIVE = "NEGATIVE"
    BOTH = "BOTH"


class NPActivationWithOrigin(BaseModel):
    tokens: list[str]
    values: list[float] = Field(description="Raw signed activations (not rescaled per example)")
    origin: str = Field(description="'top' | 'bottom' | 'band:<q_lo>-<q_hi>' as in the neuron dashboard")
    peak: int | None = Field(default=None, description="Index of the sampled firing token in this window")


class ScoreSimulationRequest(BaseModel):
    activations: list[NPActivationWithOrigin]
    explanation: str
    pole: Pole = Pole.POSITIVE
    top_offset: int = Field(default=12, description="Skip the top-k examples an explainer may have read")


class ScoreSimulationBreakdownItem(BaseModel):
    origin: str
    str_tokens: list[str]
    activations: list[float]
    predicted_level: list[float]


class ScoreSimulationResponse(BaseModel):
    score: float = Field(description="Token-level Pearson correlation on the stratified set (sim_corr)")
    scored_pole: Pole
    metrics: dict[str, float]
    breakdown: list[ScoreSimulationBreakdownItem]


def _oriented(req: ScoreSimulationRequest, pole: Pole) -> list[Example]:
    sign = -1.0 if pole == Pole.NEGATIVE else 1.0
    top_key, anti_key = ("top", "bottom") if sign > 0 else ("bottom", "top")
    tops = [a for a in req.activations if a.origin == top_key][req.top_offset : req.top_offset + 12]
    bands = [a for a in req.activations if a.origin.startswith("band:")]
    anti = [a for a in req.activations if a.origin == anti_key][:6]
    out = []
    for a, src in [(x, "top") for x in tops] + [(x, x.origin) for x in bands] + [(x, "anti") for x in anti]:
        vals = [sign * v for v in a.values]
        peak = a.peak if a.peak is not None else int(np.argmax(vals))
        out.append(Example(a.tokens, vals, src, max(vals), {"peak": peak}))
    return out


def create_app(model_path: str) -> FastAPI:
    app = FastAPI()

    @app.post("/v1/score/simulation-logprob", response_model=ScoreSimulationResponse)
    def score(req: ScoreSimulationRequest) -> ScoreSimulationResponse:
        poles = [Pole.POSITIVE, Pole.NEGATIVE] if req.pole == Pole.BOTH else [req.pole]
        best = None
        for pole in poles:
            exs = _oriented(req, pole)
            if not any(e.source == "top" for e in exs):
                raise HTTPException(400, f"No {pole.value.lower()}-pole top examples beyond the first {req.top_offset}.")
            sim = simulate(req.explanation, exs, model_path)
            m = sim_metrics(sim)
            if best is None or m["sim_corr"] > best[1]["sim_corr"]:
                best = (pole, m, sim, exs)
        pole, m, sim, exs = best
        return ScoreSimulationResponse(
            score=m["sim_corr"],
            scored_pole=pole,
            metrics={k: float(v) for k, v in m.items()},
            breakdown=[
                ScoreSimulationBreakdownItem(origin=src, str_tokens=list(map(str, toks)), activations=t.tolist(), predicted_level=p.tolist())
                for src, toks, t, p in zip(sim.sources, [window(e)[0] for e in exs], sim.true, sim.expected)
            ],
        )

    return app
