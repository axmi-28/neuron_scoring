"""Choosing the examples an explanation is scored on.

Default scoring set for one pole (all from the public dashboard, nothing needs the subject model):
  - top ranks 13..24   ("top", held out from explainers that read the top 12)
  - every quantile band ("band:*"; from p90 up to p99.999 on the positive side, and the far tail of
    the opposite side, which after orientation are non-firing texts for this pole)
  - 6 opposite-pole top examples ("anti"; hard negatives, and the test for wrong-pole labels)
Activations keep their raw magnitudes (no per-example rescaling).
"""

from __future__ import annotations

import random

from nscore.data import Example, dashboard_examples, fetch_dashboard


def scoring_set(model: str, layer: int, index: int, pole: str, n_top: int = 12, top_offset: int = 12, n_anti: int = 6, seed: int = 0) -> list[Example]:
    rec = fetch_dashboard(model, layer, index)
    groups = dashboard_examples(model, rec, pole)
    rng = random.Random(seed)
    out = groups["top"][top_offset : top_offset + n_top]
    for name, exs in groups.items():
        if name.startswith("band:"):
            out += exs
    anti = list(groups["anti"])
    rng.shuffle(anti)
    out += anti[:n_anti]
    return out


def scoring_set_aug(model: str, layer: int, index: int, pole: str, **kw) -> list[Example]:
    """scoring_set + the label-independent augmented examples (nscore/augment.py), if built."""
    from nscore.augment import aug_examples

    return scoring_set(model, layer, index, pole, **kw) + aug_examples(model, layer, index, pole)


def explainer_set(model: str, layer: int, index: int, pole: str, n: int = 12) -> list[Example]:
    """The examples an explainer is allowed to see (disjoint from scoring_set's top slice)."""
    rec = fetch_dashboard(model, layer, index)
    return dashboard_examples(model, rec, pole)["top"][:n]
