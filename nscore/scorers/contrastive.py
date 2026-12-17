"""Contrastive generation scoring (Tier 2): does the explanation let you *write* text that fires the pole,
and text that does not?

1. A generator LLM reads only the explanation and writes k texts where the described thing occurs
   ("positive") and k "near-miss" texts on the same surface topic/genre that do NOT contain it.
2. The subject model is run on all of them; we take the oriented peak activation of each text.
3. Scores (treating the generator's intent as the concept label c, the neuron's firing as prediction):
     hit_rate  = P(peak >= thr | positive)            (recall / sufficiency of the explanation)
     fpr       = P(peak >= thr | near-miss)            (specificity; catches too-narrow labels)
     f1        = F1 of firing vs. intended label      (passes both Oikarinen sanity tests)
     auroc     = AUROC(peak, intended label)          (threshold-free separation)
     peak_ratio= median positive peak / neuron's typical top peak  (how strongly it drives the neuron)
   thr = 0.3 x median peak of the neuron's top dashboard examples (same as the simulator metrics).

This needs a forward pass of the subject model, which Neuronpedia's inference server already offers
for hosted models (POST /api/activation/new), and one short generation.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field

import numpy as np

from nscore import llm
from nscore.metrics import auroc
from nscore.subject import Subject

GEN_SYSTEM = "You write short, natural text snippets for testing hypotheses about neurons in a language model. You answer only with JSON."

GEN_USER = """A neuron in a language model is described as:
"{explanation}"

Write {k} POSITIVE snippets: varied, natural text (1-2 sentences each, different genres and contexts) in which the thing described clearly occurs, so the neuron should fire strongly somewhere in the snippet.
Write {k} NEAR-MISS snippets: similar in topic, genre, length and wording to the positive ones, but in which the described thing does NOT occur, so the neuron should stay silent. Near-misses should be as close as possible to the positives while missing the key element.

Answer with JSON only: {{"positive": ["...", ...], "near_miss": ["...", ...]}}"""


GEN_USER_PAIRS = """A neuron in a language model is described as:
"{explanation}"

Write {k} pairs of short natural snippets (1-2 sentences, varied genres and contexts).
In each pair:
- "with": the described thing clearly occurs (so the neuron should fire).
- "without": the SAME snippet rewritten so that NOTHING in it matches the description any more: replace every word or phrase that fits the description with something from a clearly different, unrelated domain, keeping the rest of the sentence the same.
Double-check each "without" snippet: if any word in it still fits the description, change it.

Answer with JSON only: {{"pairs": [{{"with": "...", "without": "..."}}, ...]}}"""


def _parse(text: str) -> dict:
    m = re.search(r"\{.*\}", text, re.S)
    if not m:
        return {"positive": [], "near_miss": []}
    try:
        d = json.loads(m.group(0))
    except json.JSONDecodeError:
        # tolerate trailing commas / truncated output
        s = re.sub(r",\s*([\]}])", r"\1", m.group(0))
        try:
            d = json.loads(s)
        except json.JSONDecodeError:
            return {"positive": [], "near_miss": []}
    if "pairs" in d:
        pairs = [p for p in d["pairs"] if isinstance(p, dict) and p.get("with") and p.get("without")]
        return {"positive": [str(p["with"]) for p in pairs], "near_miss": [str(p["without"]) for p in pairs]}
    return {"positive": [str(x) for x in d.get("positive", []) if str(x).strip()], "near_miss": [str(x) for x in d.get("near_miss", []) if str(x).strip()]}


def generate_texts(explanation: str, gen_path: str, k: int = 8, seed: int = 0, mode: str = "pairs") -> dict:
    """mode "pairs": minimal-pair rewrites (default; v1 near-misses from a 4B generator often kept the concept).
    mode "sets": independent positive and near-miss sets (v1)."""
    tmpl = GEN_USER_PAIRS if mode == "pairs" else GEN_USER
    out = llm.generate(gen_path, GEN_SYSTEM, tmpl.format(explanation=explanation.strip(), k=k), max_tokens=1600, temp=0.7, seed=seed)
    return _parse(out)


@dataclass
class ContrastResult:
    hit_rate: float
    fpr: float
    f1: float
    auroc: float
    peak_ratio: float
    n_pos: int
    n_neg: int
    texts: dict = field(default_factory=dict)
    peaks: dict = field(default_factory=dict)


def score_texts(subject: Subject, layer: int, neuron: int, pole: str, texts: dict, typical_peak: float, thr_frac: float = 0.3) -> ContrastResult:
    sign = -1.0 if pole == "NEGATIVE" else 1.0
    thr = thr_frac * typical_peak

    def peaks(ts):
        return np.array([float((sign * subject.activations(subject.encode(t), layer, neuron)).max()) for t in ts]) if ts else np.array([])

    pp, pn = peaks(texts["positive"]), peaks(texts["near_miss"])
    if len(pp) == 0 or len(pn) == 0:
        return ContrastResult(float("nan"), float("nan"), float("nan"), float("nan"), float("nan"), len(pp), len(pn), texts, {})
    hit = float((pp >= thr).mean())
    fpr = float((pn >= thr).mean())
    tp, fp, fn = (pp >= thr).sum(), (pn >= thr).sum(), (pp < thr).sum()
    f1 = float(2 * tp / (2 * tp + fp + fn)) if tp + fp + fn else 0.0
    au = auroc(np.concatenate([pp, pn]), np.concatenate([np.ones(len(pp)), np.zeros(len(pn))]))
    return ContrastResult(hit, fpr, f1, au, float(np.median(pp) / typical_peak), len(pp), len(pn), texts, {"positive": pp.tolist(), "near_miss": pn.tolist()})
