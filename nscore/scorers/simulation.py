"""Logprob ("all at once") simulation of a neuron pole from its explanation.

For every token of every example, the simulator model reads the explanation and the text so far and
we take its probability distribution over the digits 0..9 ("how strongly does the neuron fire on this
token?") at that token's slot, in a single forward pass. Rows the model has not been asked about yet
are filled with the placeholder `unknown` (Bills et al. 2023), so no generation is needed.

Outputs per token: E[level] (0..9) and P(level >= 1). Metrics in nscore/metrics.py.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from nscore import llm
from nscore.data import Example

SYSTEM = (
    "You are an expert at predicting the behavior of individual neurons inside a language model. "
    "Given a short explanation of what a neuron responds to, you predict how strongly it fires on each "
    "token of a text."
)

FEWSHOT = """Example. Explanation: "the word 'cat' and other words for cats"
Text:
The\t0
 dog\t0
 chased\t0
 the\t0
 kitten\t7
 up\t0
 a\t0
 tree\t0
,\t0
 and\t0
 the\t0
 cat\t9
 hissed\t1
"""

INSTRUCTIONS = """We are studying one neuron. Its explanation:
"{explanation}"

For each token of the texts below, predict how strongly the neuron fires on that token, from 0 (not at all) to 9 (as strongly as it ever fires). The neuron is silent (0) on almost all tokens; it fires only where the explanation applies, and often only on one or two tokens. Each line is a token, a tab, and your number.

{fewshot}
Now the real texts."""

DIGITS = [str(i) for i in range(10)]


def show_token(t: str) -> str:
    t = t.replace("\n", "↵").replace("\t", "⇥").replace("\r", "")
    return t if t.strip() else t.replace(" ", "␣") or "∅"


def crop_bounds(ex: Example, before: int = 24, after: int = 8) -> tuple[int, int]:
    n = len(ex.acts)
    peak = ex.meta.get("peak")
    if peak is None or not (0 <= peak < n):
        peak = int(np.argmax(ex.acts))
    return max(0, peak - before), min(n, peak + after + 1)


def window(ex: Example, before: int = 24, after: int = 8) -> tuple[list[str], np.ndarray]:
    """Crop an example around its peak. Dashboard windows are 64 tokens with the peak inside."""
    lo, hi = crop_bounds(ex, before, after)
    return ex.tokens[lo:hi], np.asarray(ex.acts, dtype=np.float32)[lo:hi]


@dataclass
class SimOutput:
    expected: list[np.ndarray]  # per example, E[level] per token
    p_fire: list[np.ndarray]  # per example, P(level >= 1)
    true: list[np.ndarray]  # per example, oriented true activations (same crop)
    sources: list[str]
    n_prompt_tokens: int
    seconds: float
    mass: float  # mean probability mass on digit tokens (sanity: should be ~1)


def simulate(
    explanation: str,
    examples: list[Example],
    model_path: str,
    per_prompt: int = 8,
    before: int = 24,
    after: int = 8,
    fewshot: bool = True,
    placeholder: str = "unknown",
) -> SimOutput:
    """placeholder: what fills the answer of rows in the teacher-forced table.
    "unknown" (Bills et al.), "zero" (every row says 0, the most common true answer), or "self" (two passes:
    rows are filled with the rounded predictions of an "unknown" pass, then re-read)."""
    if placeholder == "self":
        first = simulate(explanation, examples, model_path, per_prompt, before, after, fewshot, "unknown")
        fills = [np.clip(np.rint(e), 0, 9).astype(int) for e in first.expected]
        out = _simulate(explanation, examples, model_path, per_prompt, before, after, fewshot, fills)
        out.n_prompt_tokens += first.n_prompt_tokens
        out.seconds += first.seconds
        return out
    if placeholder == "zero":
        fills = [np.zeros(crop_bounds(ex, before, after)[1] - crop_bounds(ex, before, after)[0], int) for ex in examples]
        return _simulate(explanation, examples, model_path, per_prompt, before, after, fewshot, fills)
    return _simulate(explanation, examples, model_path, per_prompt, before, after, fewshot, None)


def _simulate(explanation, examples, model_path, per_prompt, before, after, fewshot, fills) -> SimOutput:
    digit_ids = [llm.encode(model_path, d)[0] for d in DIGITS]
    user = INSTRUCTIONS.format(explanation=explanation.strip(), fewshot=FEWSHOT if fewshot else "")
    prefix = llm.chat_prefix_ids(model_path, SYSTEM, user)
    tab = llm.encode(model_path, "\t")
    unknown_nl = llm.encode(model_path, "unknown\n")
    cache_tok: dict[str, list[int]] = {}

    def enc(s: str) -> list[int]:
        if s not in cache_tok:
            cache_tok[s] = llm.encode(model_path, s)
        return cache_tok[s]

    crops = [window(ex, before, after) for ex in examples]
    expected, p_fire, mass_all = [None] * len(examples), [None] * len(examples), []
    n_tok, secs = 0, 0.0
    for c0 in range(0, len(crops), per_prompt):
        ids = list(prefix)
        slots: list[tuple[int, int]] = []  # (example index, position)
        for j in range(c0, min(c0 + per_prompt, len(crops))):
            ids += enc(f"Text {j - c0 + 1}:\n")
            for ti, t in enumerate(crops[j][0]):
                ids += enc(show_token(t)) + tab
                slots.append((j, len(ids) - 1))
                ids += unknown_nl if fills is None else enc(f"{int(fills[j][ti])}\n")
            ids += enc("\n")
        res = llm.slot_distributions(model_path, ids, [p for _, p in slots], digit_ids)
        n_tok += res.n_tokens
        secs += res.seconds
        mass_all.append(res.mass)
        ev = res.probs @ np.arange(10)
        pf = 1.0 - res.probs[:, 0]
        k = 0
        for j in range(c0, min(c0 + per_prompt, len(crops))):
            n = len(crops[j][0])
            expected[j] = ev[k : k + n]
            p_fire[j] = pf[k : k + n]
            k += n
    return SimOutput(
        expected=expected,
        p_fire=p_fire,
        true=[a for _, a in crops],
        sources=[ex.source for ex in examples],
        n_prompt_tokens=n_tok,
        seconds=secs,
        mass=float(np.mean(np.concatenate(mass_all))) if mass_all else float("nan"),
    )


EX_INSTRUCTIONS = """We are studying one neuron. Its explanation:
"{explanation}"

For each text, rate how strongly the neuron fires ANYWHERE in the text, from 0 (not at all) to 9 (as strongly as it ever fires). The neuron is silent (0) on most texts; it fires only where the explanation applies."""


def simulate_examples(explanation: str, examples: list[Example], model_path: str, before: int = 24, after: int = 8) -> SimOutput:
    """Example-level simulation (cheaper): one digit per example, prefix KV-cached once.
    `expected[i]` is a length-1 array with E[level] for example i; `true[i]` is the crop's true activations."""
    import time as _t

    t0 = _t.time()
    digit_ids = [llm.encode(model_path, d)[0] for d in DIGITS]
    prefix = llm.chat_prefix_ids(model_path, SYSTEM, EX_INSTRUCTIONS.format(explanation=explanation.strip()))
    crops = [window(ex, before, after) for ex in examples]
    suffixes = [llm.encode(model_path, "Text: " + "".join(t).replace("\n", " ") + "\nRating (0-9): ") for t, _ in crops]
    probs, n_tok = llm.prefix_then_suffixes(model_path, prefix, suffixes, digit_ids)
    ev = probs @ np.arange(10)
    return SimOutput(
        expected=[np.array([e]) for e in ev],
        p_fire=[np.array([1 - p[0]]) for p in probs],
        true=[a for _, a in crops],
        sources=[ex.source for ex in examples],
        n_prompt_tokens=n_tok,
        seconds=_t.time() - t0,
        mass=1.0,
    )


def example_metrics(sim: SimOutput) -> dict:
    from nscore.metrics import auprc, auroc, firing_threshold, pearson

    pred = np.array([e[0] for e in sim.expected])
    peak = np.array([max(t.max(), 0) for t in sim.true])
    thr = firing_threshold(sim.true, sim.sources)
    return {"exl_corr": pearson(pred, peak), "exl_auprc": auprc(pred, peak >= thr), "exl_auroc": auroc(pred, peak >= thr), "prompt_tokens": sim.n_prompt_tokens, "seconds": sim.seconds}
