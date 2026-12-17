"""KL-recovery ("substitution") scoring, after Goodfire (2026), for one neuron pole.

For each held-out passage:
  clean   = subject model as is
  zero    = the pole's activations set to 0 wherever the neuron is on the pole's side
  sim     = those same positions set to the activation the *simulator* predicts from the explanation
damage(x) = sum_t KL(clean_t || x_t).  recovery = 1 - mean damage(sim) / mean damage(zero).

Predicted level -> activation uses a per-neuron lookup table fit on a *separate* calibration split
(mean true activation among calibration tokens with that rounded predicted level), so the simulator
only needs to rank tokens, not know the neuron's scale. The "perfect reader" ceiling quantizes the
true activation to the nearest table entry. An "uninformed" baseline puts the pole's mean activation
on every pole-side token.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from nscore.data import Example
from nscore.scorers.simulation import crop_bounds, simulate
from nscore.subject import Subject, kl_per_position


def fit_table(levels: np.ndarray, true: np.ndarray, n_levels: int = 10) -> np.ndarray:
    lv = np.clip(np.rint(levels), 0, n_levels - 1).astype(int)
    tab = np.full(n_levels, np.nan)
    for k in range(n_levels):
        m = lv == k
        if m.sum() >= 2:
            tab[k] = np.clip(true[m], 0, None).mean()
    # fill gaps monotonically: level 0 -> 0, missing levels by interpolation, then enforce monotone
    if np.isnan(tab[0]):
        tab[0] = 0.0
    idx = np.where(~np.isnan(tab))[0]
    tab = np.interp(np.arange(n_levels), idx, tab[idx])
    if np.isnan(tab[-1]) or idx.max() < n_levels - 1:
        top = max(true.max(), tab[idx.max()])
        tab[idx.max() :] = np.linspace(tab[idx.max()], top, n_levels - idx.max())
    return np.maximum.accumulate(tab)


_BASE_CACHE: dict = {}


@dataclass
class KLResult:
    recovery: float
    ceiling: float
    uninformed: float
    recovery_of_ceiling: float
    damage_zero: float
    n_passages: int
    lift: float = float("nan")  # (recovery - uninformed) / (ceiling - uninformed)


def kl_recovery(
    subject: Subject,
    layer: int,
    neuron: int,
    pole: str,
    explanation: str,
    calib: list[Example],
    passages: list[Example],
    sim_path: str,
    sim_kwargs: dict | None = None,
) -> KLResult:
    sim_kwargs = sim_kwargs or {}
    sign = -1.0 if pole == "NEGATIVE" else 1.0
    # 1) lookup table from the calibration split
    cs = simulate(explanation, calib, sim_path, **sim_kwargs)
    table = fit_table(np.concatenate(cs.expected), np.concatenate(cs.true))
    # 2) simulate the passages (same crop as the passages we run through the subject model)
    ps = simulate(explanation, passages, sim_path, **sim_kwargs)
    # label-independent ceiling: 10 levels = 0 + 9 equal-mass bins of the pole-side true activations
    ctrue = np.clip(np.concatenate(cs.true), 0, None)
    pos = ctrue[ctrue > 0]
    edges = np.quantile(pos, np.linspace(0, 1, 10)) if len(pos) else np.zeros(10)
    ceil_table = np.array([0.0] + [pos[(pos >= a) & (pos <= b)].mean() if ((pos >= a) & (pos <= b)).any() else (a + b) / 2 for a, b in zip(edges[:-1], edges[1:])])
    dz, ds, dc, du = [], [], [], []
    pole_mean = np.mean([np.clip(t, 0, None)[np.clip(t, 0, None) > 0].mean() for t in ps.true if (t > 0).any()] or [0.0])
    for ex, ev in zip(passages, ps.expected):
        lo, hi = crop_bounds(ex, **{k: v for k, v in sim_kwargs.items() if k in ("before", "after")})
        ids = list(ex.meta["ids"][lo:hi]) if "ids" in ex.meta else subject.encode("".join(ex.tokens[lo:hi]))
        lp_clean, act = subject.logprobs(ids, layer, neuron)
        oriented = sign * act
        side = oriented > 0
        if not side.any():
            continue
        # dashboard token ids are used directly, so predictions align 1:1 with positions
        pred_lv = np.zeros(len(ids))
        n = min(len(ids), len(ev))
        pred_lv[:n] = ev[:n]

        def run(values_oriented):
            ov = np.full(len(ids), np.nan, np.float32)
            ov[side] = sign * values_oriented[side]
            lp, _ = subject.logprobs(ids, layer, neuron, ov)
            return float(kl_per_position(lp_clean, lp).sum())

        zero = np.zeros(len(ids))
        sim_vals = table[np.clip(np.rint(pred_lv), 0, 9).astype(int)]
        nearest = ceil_table[np.abs(oriented[:, None] - ceil_table[None, :]).argmin(1)]
        # label-independent runs are cached per passage (they do not depend on the explanation)
        ck = (layer, neuron, pole, tuple(ids))
        if ck not in _BASE_CACHE:
            _BASE_CACHE[ck] = (run(zero), run(nearest), run(np.full(len(ids), pole_mean)))
        z_, c_, u_ = _BASE_CACHE[ck]
        dz.append(z_)
        ds.append(run(sim_vals))
        dc.append(c_)
        du.append(u_)
    dz_m = float(np.mean(dz)) if dz else float("nan")

    def rec(d):
        return 1.0 - float(np.mean(d)) / dz_m if dz and dz_m > 0 else float("nan")

    r, c = rec(ds), rec(dc)
    u = rec(du)
    return KLResult(recovery=r, ceiling=c, uninformed=u, recovery_of_ceiling=r / c if c and c > 0 else float("nan"), damage_zero=dz_m, n_passages=len(dz), lift=(r - u) / (c - u) if c - u > 1e-6 else float("nan"))
