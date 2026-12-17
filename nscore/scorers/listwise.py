"""Listwise judge: the cheapest way to "sort the 10 explanations".

Show the judge one neuron's evidence once (held-out examples with the peak token marked and a 0-9 level,
including weak quantile-band and non-firing examples), then all candidate labels as A, B, C, ...; read
the next-token distribution over the letters. Position bias is removed by averaging over all cyclic
shifts of the candidate order. Cost: n_candidates forward passes of ~1.5k tokens for ALL labels of a
neuron together (vs. one simulation per label).

Weakness by construction: the score is relative (a softmax over the given candidates), so it cannot say
whether the best label is good, only which is best; pair it with an absolute scorer.
"""

from __future__ import annotations

import random

import numpy as np

from nscore import llm
from nscore.data import Example

SYSTEM = "You are an expert at interpreting neurons in language models. Answer with a single letter."
LETTERS = "ABCDEFGHIJ"


def _evidence(exs: list[Example], typical: float, n_top: int = 6, n_band: int = 8, n_anti: int = 2, seed: int = 0) -> str:
    rng = random.Random(seed)
    top = [e for e in exs if e.source == "top"][:n_top]
    band = [e for e in exs if e.source.startswith("band")]
    band = sorted(rng.sample(band, min(n_band, len(band))), key=lambda e: -e.max_act)
    anti = [e for e in exs if e.source == "anti"][:n_anti]
    lines = []
    for e in top + band + anti:
        acts = np.asarray(e.acts)
        p = int(np.argmax(acts))
        lvl = int(np.clip(round(9 * max(acts[p], 0) / typical), 0, 9))
        lo = max(0, p - 18)
        s = "".join(e.tokens[lo:p]) + ("[[" + e.tokens[p] + "]]" if lvl > 0 else e.tokens[p]) + "".join(e.tokens[p + 1 : p + 5])
        lines.append(f"({lvl}) " + s.replace("\n", " ").strip())
    rng.shuffle(lines)
    return "\n".join(lines)


def judge(labels: list[str], exs: list[Example], model_path: str, typical: float) -> np.ndarray:
    """Return the mean probability (over cyclic shifts) that each label is the best description."""
    n = len(labels)
    ev = _evidence(exs, typical)
    letter_ids = [llm.encode(model_path, L)[0] for L in LETTERS[:n]]
    acc = np.zeros(n)
    for shift in range(n):
        order = [(i + shift) % n for i in range(n)]
        opts = "\n".join(f"{LETTERS[j]}. {labels[i]}" for j, i in enumerate(order))
        user = (
            "Text snippets from a corpus. The number in parentheses is how strongly one neuron fires (0 = not at all, 9 = its "
            "strongest); the [[marked]] token is where it fires most.\n\n" + ev + "\n\nWhich description best predicts where and how "
            "strongly this neuron fires, including the weak and zero cases (not too broad, not too narrow)?\n\n" + opts + "\n\nAnswer:"
        )
        ids = llm.chat_prefix_ids(model_path, SYSTEM, user)
        r = llm.slot_distributions(model_path, ids, [len(ids) - 1], letter_ids)
        p = r.probs[0]
        for j, i in enumerate(order):
            acc[i] += p[j]
    return acc / n
