"""Write controlled variants of each explanation for the sanity tests (Oikarinen et al. 2025 analogs):
  broader    – a strictly more general description (Extra-Labels test: score should drop)
  narrower   – a strictly more specific sub-case (Missing-Labels test: score should drop)
  paraphrase – same meaning, different words (score should stay about the same)
Output: data/variants.jsonl keyed by explanation id.

usage: python scripts/make_variants.py --gen qwen3-4b-it --n-items 40
"""

import argparse
import json
import random
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from nscore import llm  # noqa: E402
from nscore.models import resolve  # noqa: E402
from scripts.run_matching import items_from  # noqa: E402

SYSTEM = "You rewrite short descriptions of patterns in text. Answer only with JSON."
USER = """Description of a pattern in text (words or contexts it covers): "{text}"

Write three rewrites:
- "broader": a clearly MORE GENERAL description that includes the original as one part of a larger category (e.g. "wine names" -> "food and drink"; "Python list indexing" -> "programming code").
- "narrower": a clearly MORE SPECIFIC description that covers only one small part of the original (e.g. "wine names" -> "the word 'Bordeaux'"; "emotional words" -> "the word 'grief'").
- "paraphrase": the same meaning in different words, same specificity.
Stay in the same subject area as the original. The rewrites describe text, not neurons or AI.
Keep each under 15 words. JSON only: {{"broader": "...", "narrower": "...", "paraphrase": "..."}}"""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gen", default="qwen3-4b-it")
    ap.add_argument("--n-items", type=int, default=40)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    path = resolve(args.gen)
    rows = [json.loads(l) for l in open(ROOT / "data" / "neurons.jsonl")]
    items = items_from(rows)
    random.Random(args.seed).shuffle(items)
    out = ROOT / "data" / "variants.jsonl"
    done = {json.loads(l)["id"] for l in open(out)} if out.exists() else set()
    with out.open("a") as f:
        for it in items[: args.n_items]:
            if it["id"] in done:
                continue
            txt = llm.generate(path, SYSTEM, USER.format(text=it["text"]), max_tokens=200, temp=0.3)
            m = re.search(r"\{.*\}", txt, re.S)
            try:
                v = json.loads(m.group(0)) if m else {}
            except json.JSONDecodeError:
                v = {}
            if not all(k in v for k in ("broader", "narrower", "paraphrase")):
                print("bad", it["text"], txt[:200], file=sys.stderr)
                continue
            f.write(json.dumps({"id": it["id"], "text": it["text"], **{k: v[k] for k in ("broader", "narrower", "paraphrase")}}) + "\n")
            print(it["text"][:50], "|", v["broader"], "|", v["narrower"], file=sys.stderr)


if __name__ == "__main__":
    main()
