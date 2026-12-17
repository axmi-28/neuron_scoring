"""Label-independent hard examples for a neuron pole ("augmented scoring set", Tier 1.5).

Problem: dashboard bands are sampled by activation quantile, so they are mostly random topics. A too-broad
label ("food and drink" for a wine neuron) is only penalized if the scoring set contains on-topic text that
does NOT fire. Those texts exist only if you go looking for them.

Fix (once per neuron-pole, shared by every label scored on it, so it is fair across labels):
  1. a generator LLM reads the pole's top examples (NOT any label) and writes topical variants: texts in the
     same domain/genre with the same or related vocabulary;
  2. the subject model computes the pole's true activation on every variant;
  3. variants are added to the scoring set with their true activations, cropped around their peak.
Some variants fire (extra held-out positives), many do not (hard negatives). Cost: one generation + ~16
short forward passes per neuron-pole, amortized over all labels of that neuron.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np

from nscore import llm
from nscore.data import CACHE, Example, dashboard_examples, fetch_dashboard
from nscore.subject import Subject

SYSTEM = "You write short natural text snippets. Answer only with JSON."
USER = """Here are text snippets from a corpus. The part around the marked [[token]] is what they have in common:

{examples}

Write {k} NEW snippets (1-2 sentences each), in two groups:
- "related" ({h}): same subject area and similar vocabulary as the marked parts, with variations (different specific words, contexts, languages, genres).
- "sibling" ({h}): a SIBLING topic from the same broader category, which does not contain the specific kind of thing marked above (e.g. if the marked parts are about wine, write about beer, cooking or restaurants; if about Python imports, write about other Python code; if about grief, write about other emotions).
Do not copy the snippets. Vary length, style and context.

JSON only: {{"related": ["...", ...], "sibling": ["...", ...]}}"""


def _show(ex: Example, before: int = 20, after: int = 6) -> str:
    p = ex.meta.get("peak", int(np.argmax(ex.acts)))
    toks = ex.tokens
    s = "".join(toks[max(0, p - before) : p]) + "[[" + toks[p] + "]]" + "".join(toks[p + 1 : p + 1 + after])
    return s.replace("\n", " ").strip()


def build(subject: Subject, gen_path: str, model: str, layer: int, index: int, pole: str, k: int = 16, n_show: int = 8, seed: int = 0) -> list[dict]:
    path = CACHE / model / "aug" / f"{layer}_{index}_{pole}.json"
    if path.exists():
        return json.loads(path.read_text())
    rec = fetch_dashboard(model, layer, index)
    tops = dashboard_examples(model, rec, pole)["top"][:n_show]  # the explainer-visible slice
    prompt = USER.format(examples="\n".join(f"- {_show(e)}" for e in tops), k=k, h=k // 2)
    out = llm.generate(gen_path, SYSTEM, prompt, max_tokens=1500, temp=0.8, seed=seed)
    m = re.search(r"\{.*\}", out, re.S)
    try:
        d = json.loads(m.group(0)) if m else {}
        snippets = [str(x) for x in d.get("related", [])] + [str(x) for x in d.get("sibling", [])] + [str(x) for x in d.get("snippets", [])]
    except json.JSONDecodeError:
        snippets = re.findall(r'"([^"]{20,})"', out)
    sign = -1.0 if pole == "NEGATIVE" else 1.0
    rows = []
    for s in snippets[: k + 2]:
        ids = subject.encode(s)
        if len(ids) < 4:
            continue
        acts = sign * subject.activations(ids, layer, index)
        rows.append({"text": s, "ids": ids, "tokens": [subject.tok.decode([i]) for i in ids], "acts": acts.tolist()})
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(rows))
    return rows


def aug_examples(model: str, layer: int, index: int, pole: str) -> list[Example]:
    path = CACHE / model / "aug" / f"{layer}_{index}_{pole}.json"
    if not path.exists():
        return []
    out = []
    for r in json.loads(path.read_text()):
        acts = r["acts"]
        out.append(Example(r["tokens"], acts, "aug", max(acts), {"ids": r["ids"], "peak": int(np.argmax(acts))}))
    return out


def load_or_none(model: str, layer: int, index: int, pole: str) -> Path | None:
    p = CACHE / model / "aug" / f"{layer}_{index}_{pole}.json"
    return p if p.exists() else None
