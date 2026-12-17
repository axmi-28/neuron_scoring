"""Build augmented examples for every neuron-pole in data/variants.jsonl (needs generator + subject model)."""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from nscore.augment import build  # noqa: E402
from nscore.models import resolve  # noqa: E402
from nscore.subject import Subject  # noqa: E402
from scripts.run_matching import items_from  # noqa: E402

subj = Subject(resolve("qwen3-8b-8bit"))
gen = resolve(sys.argv[1] if len(sys.argv) > 1 else "qwen3-4b-it")
rows = [json.loads(l) for l in open(ROOT / "data" / "neurons.jsonl")]
by_id = {it["id"]: it for it in items_from(rows)}
seen = set()
for l in open(ROOT / "data" / "variants.jsonl"):
    it = by_id[json.loads(l)["id"]]
    for pole in (["POSITIVE", "NEGATIVE"] if it["pole"] == "BOTH" else [it["pole"]]):
        key = (it["layer"], it["index"], pole)
        if key in seen:
            continue
        seen.add(key)
        rs = build(subj, gen, "qwen3-8b", it["layer"], it["index"], pole)
        import numpy as np
        print(key, len(rs), "peaks", np.round(sorted(max(r["acts"]) for r in rs), 1).tolist(), file=sys.stderr, flush=True)
