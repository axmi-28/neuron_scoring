"""Two new controls that need the simulator.

gloss  : false-gloss test (Govind et al. 2026). For each sanity label, write a FALSE gloss that names the same
         words / peak tokens but claims a different meaning or context. A score that only tracks token naming
         cannot tell them apart. Scored token-level and example-level on the label's pole.
offset : random-offset windows (Chen 2026). Our crops put the sampled peak 24 tokens in, so a position-only
         rule beats every label on token-level correlation. Re-crop every example to 33 tokens with the peak at
         a random offset and rerun token-level matching (own + 2 other labels) on a subset.

usage: python scripts/run_gloss_offset.py gloss-gen | gloss | offset [--n 24]
"""

import argparse
import json
import random
import re
import sys
from collections import Counter
from copy import deepcopy
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from nscore import llm  # noqa: E402
from nscore.examples import explainer_set, scoring_set  # noqa: E402
from nscore.metrics import sim_metrics  # noqa: E402
from nscore.models import resolve  # noqa: E402
from nscore.scorers.simulation import example_metrics, simulate, simulate_examples  # noqa: E402
from scripts.analyze_controls import components  # noqa: E402
from scripts.run_matching import cached_sim, items_from  # noqa: E402

SIM = "qwen3-4b-it"
GLOSS = ROOT / "data" / "false_gloss.jsonl"

SYSTEM = "You rewrite short descriptions of patterns in text. Answer only with JSON."
USER = """A description of where a pattern occurs in text: "{text}"
The words where it is strongest in real examples: {peaks}

Write a FALSE description: it must name the SAME key words (reuse them literally), but claim they matter in a clearly DIFFERENT sense, context or topic that the original does not cover (e.g. "wine tasting notes like tea, cherry, oak" -> "the words tea, cherry and oak as names of trees and garden plants"; "Python list indexing with brackets" -> "square brackets around editorial insertions in quoted speech").
Keep it under 20 words, plain description of text, not of neurons or AI. JSON only: {{"false_gloss": "..."}}"""


def peak_tokens(it, k=6):
    exs = explainer_set("qwen3-8b", it["layer"], it["index"], it["pole"])
    c = Counter(ex.tokens[int(np.argmax(ex.acts))].strip() for ex in exs)
    return ", ".join(f"'{t}'" for t, _ in c.most_common(k) if t)


def gloss_gen():
    path = resolve(SIM)
    rows = [json.loads(l) for l in open(ROOT / "data" / "neurons.jsonl")]
    by_id = {it["id"]: it for it in items_from(rows)}
    done = {json.loads(l)["id"] for l in open(GLOSS)} if GLOSS.exists() else set()
    with GLOSS.open("a") as f:
        for v in (json.loads(l) for l in open(ROOT / "data" / "variants.jsonl")):
            it = by_id.get(v["id"])
            if not it or it["pole"] == "BOTH" or v["id"] in done:
                continue
            pk = peak_tokens(it)
            txt = llm.generate(path, SYSTEM, USER.format(text=v["text"], peaks=pk), max_tokens=120, temp=0.3)
            m = re.search(r"\{.*\}", txt, re.S)
            try:
                g = json.loads(m.group(0))["false_gloss"] if m else None
            except (json.JSONDecodeError, KeyError):
                g = None
            if not g:
                print("bad", v["text"], txt[:200], file=sys.stderr)
                continue
            f.write(json.dumps({"id": v["id"], "text": v["text"], "peaks": pk, "false_gloss": g}) + "\n")
            print(v["text"][:50], "|", pk, "|", g, file=sys.stderr)


def gloss_score():
    path = resolve(SIM)
    rows = [json.loads(l) for l in open(ROOT / "data" / "neurons.jsonl")]
    by_id = {it["id"]: it for it in items_from(rows)}
    out = (ROOT / "results" / f"gloss_{SIM}.jsonl").open("w")
    for g in (json.loads(l) for l in open(GLOSS)):
        it = by_id[g["id"]]
        exs = scoring_set("qwen3-8b", it["layer"], it["index"], it["pole"])
        rec = {"id": g["id"], "pole": it["pole"], "type": it["type"], "text": g["text"], "false_gloss": g["false_gloss"]}
        for kind, text in (("own", g["text"]), ("false_gloss", g["false_gloss"])):
            tk = cached_sim({"sim": SIM, "fs": 1, "text": text, "n": [it["layer"], it["index"], it["pole"]], "set": "v1"}, lambda: simulate(text, exs, path))
            ek = cached_sim({"sim": SIM, "text": text, "n": [it["layer"], it["index"], it["pole"]], "set": "v1", "mode": "exl"}, lambda: simulate_examples(text, exs, path))
            rec[kind] = {**components(tk), **example_metrics(ek)}
        out.write(json.dumps(rec) + "\n")
        out.flush()
        print(g["text"][:40], "|", g["false_gloss"][:50], rec["own"]["exl_auprc"], rec["false_gloss"]["exl_auprc"], file=sys.stderr)


def offset_examples(exs, rng, length=33):
    out = []
    for ex in exs:
        p = ex.meta.get("peak")
        p = int(np.argmax(ex.acts)) if p is None or not (0 <= p < len(ex.acts)) else p
        n = len(ex.acts)
        off = rng.randint(2, length - 3)
        lo = max(0, min(p - off, n - length))
        e = deepcopy(ex)
        e.tokens, e.acts = ex.tokens[lo : lo + length], list(ex.acts[lo : lo + length])
        e.meta = {**ex.meta, "peak": None}
        out.append(e)
    return out


def offset(n_items):
    path = resolve(SIM)
    rows = [json.loads(l) for l in open(ROOT / "results" / f"matching_{SIM}.jsonl")]
    by_item = {}
    for r in rows:
        by_item.setdefault(r["item"], []).append(r)
    out = (ROOT / "results" / f"offset_{SIM}.jsonl").open("w")
    for item in sorted(by_item)[:n_items]:
        cands = by_item[item][:3]  # own + 2 others
        r0 = cands[0]
        pole = r0["scored_pole"]
        exs = offset_examples(scoring_set("qwen3-8b", r0["layer"], r0["index"], pole), random.Random(item))
        # explanation-free position rule on the new windows: centre position
        for c in cands:
            key = {"sim": SIM, "fs": 1, "text": c["text"], "n": [r0["layer"], r0["index"], pole], "set": "offset33"}
            s = cached_sim(key, lambda: simulate(c["text"], exs, path, before=64, after=64))
            base = cached_sim({"sim": SIM, "fs": 1, "text": c["text"], "n": [r0["layer"], r0["index"], pole], "set": "v1"}, lambda: None)
            row = {"item": item, "kind": c["kind"], "text": c["text"], "offset": components(s), "centred": components(base) if base is not None else None}
            if c["kind"] == "own":
                centre = [np.eye(len(t))[len(t) // 2] for t in s.true]
                fake = type(s)(expected=centre, p_fire=centre, true=s.true, sources=s.sources, n_prompt_tokens=0, seconds=0, mass=1)
                row["centre_rule"] = components(fake)
            out.write(json.dumps(row) + "\n")
            out.flush()
        print(item, r0["text"][:50], file=sys.stderr)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["gloss-gen", "gloss", "offset"])
    ap.add_argument("--n", type=int, default=24)
    a = ap.parse_args()
    {"gloss-gen": gloss_gen, "gloss": gloss_score, "offset": lambda: offset(a.n)}[a.cmd]()
