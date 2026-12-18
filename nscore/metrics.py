"""Metrics that turn simulated vs. true activations into scores.

Chosen to pass Oikarinen et al.'s (2025) Missing/Extra-label sanity tests: Pearson correlation over a
*stratified* sample (not top-only, not top+uniform-random), and AUPRC. Balanced accuracy is kept only
to reproduce the legacy scorers.
"""

from __future__ import annotations

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score


def pearson(x, y) -> float:
    x, y = np.asarray(x, float), np.asarray(y, float)
    if len(x) < 3 or x.std() < 1e-9 or y.std() < 1e-9:
        return 0.0
    return float(np.corrcoef(x, y)[0, 1])


def auprc(scores, labels) -> float:
    labels = np.asarray(labels, bool)
    if labels.all() or not labels.any():
        return float("nan")
    return float(average_precision_score(labels, scores))


def auroc(scores, labels) -> float:
    labels = np.asarray(labels, bool)
    if labels.all() or not labels.any():
        return float("nan")
    return float(roc_auc_score(labels, scores))


def balanced_accuracy(pred, truth) -> float:
    pred, truth = np.asarray(pred, bool), np.asarray(truth, bool)
    if truth.all() or not truth.any():
        return 0.0
    return 0.5 * (pred[truth].mean() + (~pred[~truth]).mean())


def firing_threshold(true_by_example: list[np.ndarray], sources: list[str], frac: float = 0.3) -> float:
    """A token 'fires' if it reaches `frac` of the median peak of the top examples."""
    peaks = [a.max() for a, s in zip(true_by_example, sources) if s == "top" and len(a)]
    if not peaks:
        peaks = [max(a.max() for a in true_by_example if len(a))]
    return frac * float(np.median(peaks))


def permutation_p(sim, n_perm: int = 200, seed: int = 0) -> float:
    """Falsifier for one score: re-pair predictions with the true activations of *other* examples of the same
    crop length (a fake neuron with the real marginal), and report P(perm sim_corr >= observed). No extra LLM
    calls. Analogous to Model Mapper's random pseudo-neurons."""
    rng = np.random.default_rng(seed)
    obs = pearson(np.concatenate(sim.expected), np.clip(np.concatenate(sim.true), 0, None))
    by_len: dict[int, list[int]] = {}
    for i, t in enumerate(sim.true):
        by_len.setdefault(len(t), []).append(i)
    ge = 0
    for _ in range(n_perm):
        perm = list(range(len(sim.true)))
        for ids in by_len.values():
            sh = rng.permutation(ids)
            for a, b in zip(ids, sh):
                perm[a] = b
        tr = np.clip(np.concatenate([sim.true[perm[i]] for i in range(len(sim.true))]), 0, None)
        ge += pearson(np.concatenate(sim.expected), tr) >= obs
    return (ge + 1) / (n_perm + 1)


def sim_metrics(sim) -> dict:
    """All metrics for one SimOutput (see scorers/simulation.py)."""
    ev = np.concatenate(sim.expected)
    tr = np.clip(np.concatenate(sim.true), 0, None)
    thr = firing_threshold(sim.true, sim.sources)
    ex_pred = np.array([e.max() for e in sim.expected])
    ex_true = np.array([max(t.max(), 0) for t in sim.true])
    is_top = np.array([s == "top" for s in sim.sources])
    top_mask = np.concatenate([[s == "top"] * len(e) for s, e in zip(sim.sources, sim.expected)])
    out = {
        "sim_corr": pearson(ev, tr),  # token-level, stratified sample (the headline score)
        "sim_corr_top": pearson(ev[top_mask], tr[top_mask]) if top_mask.any() else float("nan"),
        "token_auprc": auprc(ev, tr >= thr),
        "ex_corr": pearson(ex_pred, ex_true),
        "ex_auprc": auprc(ex_pred, ex_true >= thr),
        "ex_auroc": auroc(ex_pred, ex_true >= thr),
        "top_vs_rest_auroc": auroc(ex_pred, is_top),
        "mean_pred_top": float(ex_pred[is_top].mean()) if is_top.any() else float("nan"),
        "mean_pred_rest": float(ex_pred[~is_top].mean()) if (~is_top).any() else float("nan"),
        "threshold": thr,
        "n_tokens": int(len(ev)),
        "pos_rate": float((tr >= thr).mean()),
        "digit_mass": sim.mass,
        "prompt_tokens": sim.n_prompt_tokens,
        "seconds": sim.seconds,
    }
    return out


def paired_bootstrap(sim_a, sim_b, n_boot: int = 500, seed: int = 0) -> float:
    """P(label A's correlation > label B's) under resampling of examples, for two labels simulated on the SAME
    examples. No extra LLM calls. Use it to show near-ties as ties when sorting a neuron's labels.
    Works for token-level SimOutputs (Pearson over tokens) and example-level ones (expected[i] has length 1:
    Pearson of the rating vs. the example's peak activation)."""
    rng = np.random.default_rng(seed)
    n = len(sim_a.true)
    example_level = len(sim_a.expected[0]) == 1 and len(sim_a.true[0]) > 1
    if example_level:
        ea = np.array([e[0] for e in sim_a.expected])
        eb = np.array([e[0] for e in sim_b.expected])
        pk = np.array([max(float(np.max(t)), 0.0) for t in sim_a.true])
    else:
        ea, eb, tr = sim_a.expected, sim_b.expected, [np.clip(t, 0, None) for t in sim_a.true]
    wins = 0
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        if example_level:
            wins += pearson(ea[idx], pk[idx]) > pearson(eb[idx], pk[idx])
        else:
            t = np.concatenate([tr[i] for i in idx])
            wins += pearson(np.concatenate([ea[i] for i in idx]), t) > pearson(np.concatenate([eb[i] for i in idx]), t)
    return wins / n_boot


def label_diagnostics(exl_sim=None, tok_sim=None, cut: float = 4.5) -> dict:
    """What a reader of the ranking wants to know about one label on one pole (RESULTS §17):
      recall          share of held-out firing texts the label rates >= `cut` (example-level ratings)
      false_alarm     share of quiet texts (low bands + opposite pole) rated >= `cut`
      false_alarm_opp share of opposite-pole texts rated >= `cut` (high = probably the other pole's label)
      localization    in firing texts, is the token the label predicts highest a firing token (token-level)
    Magnitude is left out on purpose: labels carry no information about firing size (§17)."""
    out = {}
    if exl_sim is not None:
        pred = np.array([e[0] for e in exl_sim.expected])
        peak = np.array([max(float(t.max()), 0.0) for t in exl_sim.true])
        fires = peak >= firing_threshold(exl_sim.true, exl_sim.sources)
        opp = np.array([s.startswith("anti") for s in exl_sim.sources])
        out["recall"] = float((pred[fires] >= cut).mean()) if fires.any() else float("nan")
        out["false_alarm"] = float((pred[~fires] >= cut).mean()) if (~fires).any() else float("nan")
        out["false_alarm_opp"] = float((pred[opp] >= cut).mean()) if opp.any() else float("nan")
    if tok_sim is not None:
        thr = firing_threshold(tok_sim.true, tok_sim.sources)
        hits = [float(t[int(np.argmax(e))] >= thr) for e, t in zip(tok_sim.expected, tok_sim.true) if t.max() >= thr]
        out["localization"] = float(np.mean(hits)) if hits else float("nan")
    return out
