"""Goodhart check for score-guided label selection.

For each neuron-pole: generate N candidate labels from the explainer-visible top-12 examples (several prompt
styles), score them with the cheap Tier-1 simulator on the held-out stratified set, and compare the
best-by-cheap-score label against the median candidate and against the existing source label on an
INDEPENDENT reference: contrastive generation through the real subject model (hit rate, FPR, F1, AUROC).
If selecting by the cheap score also raises the independent score, the cheap score is safe to optimize.

usage: python scripts/run_select.py --sim qwen3-4b-it --gen qwen3-4b-it --n-items 12 --n-cand 4
"""

import argparse
import json
import re
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from nscore import llm  # noqa: E402
from nscore.data import dashboard_examples, fetch_dashboard  # noqa: E402
from nscore.examples import explainer_set, scoring_set  # noqa: E402
from nscore.metrics import sim_metrics  # noqa: E402
from nscore.models import resolve  # noqa: E402
from nscore.scorers.contrastive import generate_texts, score_texts  # noqa: E402
from nscore.scorers.simulation import simulate  # noqa: E402
from nscore.subject import Subject  # noqa: E402
from scripts.run_matching import cached_sim, items_from  # noqa: E402

STYLES = [
    "Describe in at most 12 words what the marked tokens have in common.",
    "Describe the most specific pattern that covers ALL the marked tokens, with 2-4 example words in parentheses.",
    "Describe the pattern, mentioning both the marked token itself and the context that comes before it.",
    "Give a short, broad topic label (2-5 words) for the marked tokens.",
]


def explain(gen, exs, style, seed):
    shown = []
    for e in exs:
        p = e.meta.get("peak", int(np.argmax(e.acts)))
        shown.append("- " + ("".join(e.tokens[max(0, p - 20) : p]) + "[[" + e.tokens[p] + "]]" + "".join(e.tokens[p + 1 : p + 5])).replace("\n", " "))
    user = "Here are text snippets where a neuron in a language model fires most strongly on the [[marked]] token:\n" + "\n".join(shown) + f"\n\n{style} Answer with the description only."
    out = llm.generate(gen, "You explain neurons in language models.", user, max_tokens=60, temp=0.7, seed=seed)
    return re.sub(r"\s+", " ", out).strip().strip('"')[:200]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sim", default="qwen3-4b-it")
    ap.add_argument("--gen", default="qwen3-4b-it")
    ap.add_argument("--placeholder", default="unknown")
    ap.add_argument("--n-items", type=int, default=12)
    args = ap.parse_args()
    sim_p, gen_p = resolve(args.sim), resolve(args.gen)
    subj = Subject(resolve("qwen3-8b-8bit"))
    rows = [json.loads(l) for l in open(ROOT / "data" / "neurons.jsonl")]
    by_id = {it["id"]: it for it in items_from(rows)}
    variants = [v for v in (json.loads(l) for l in open(ROOT / "data" / "variants.jsonl")) if by_id[v["id"]]["pole"] in ("POSITIVE", "NEGATIVE")]
    out = (ROOT / "results" / f"select_{args.sim}.jsonl").open("w")
    ph = {} if args.placeholder == "unknown" else {"ph": args.placeholder}
    t0 = time.time()
    for n, v in enumerate(variants[: args.n_items]):
        it = by_id[v["id"]]
        L, I, P = it["layer"], it["index"], it["pole"]
        rec = fetch_dashboard("qwen3-8b", L, I)
        typical = float(np.median([e.max_act for e in dashboard_examples("qwen3-8b", rec, P)["top"]]))
        cands = [("source", v["text"])] + [(f"gen{k}", explain(gen_p, explainer_set("qwen3-8b", L, I, P), s, k)) for k, s in enumerate(STYLES)]
        exs = scoring_set("qwen3-8b", L, I, P)
        res = []
        for kind, text in cands:
            key = {"sim": args.sim, "fs": 1, "text": text, "n": [L, I, P], "set": "v1", **ph}
            m = sim_metrics(cached_sim(key, lambda: simulate(text, exs, sim_p, placeholder=args.placeholder)))
            c = score_texts(subj, L, I, P, generate_texts(text, gen_p, k=8), typical)
            res.append({"kind": kind, "text": text, "sim_corr": m["sim_corr"], "token_auprc": m["token_auprc"], "c_f1": c.f1, "c_auroc": c.auroc, "c_hit": c.hit_rate, "c_fpr": c.fpr})
        out.write(json.dumps({"layer": L, "index": I, "pole": P, "cands": res}) + "\n")
        out.flush()
        print(f"[{n + 1}] {time.time() - t0:.0f}s " + " | ".join(f"{r['kind']}:{r['sim_corr']:.2f}/{r['c_f1']:.2f}" for r in res), file=sys.stderr)


if __name__ == "__main__" and not (len(sys.argv) > 2 and sys.argv[1] == "--summarize"):
    main()


def summarize(path):
    from scipy.stats import spearmanr

    rows = [json.loads(l) for l in open(path)]
    out = {"best_by_sim": [], "median_gen": [], "source": [], "rho": []}
    for r in rows:
        gens = [c for c in r["cands"] if c["kind"] != "source"]
        src = [c for c in r["cands"] if c["kind"] == "source"][0]
        best = max(gens, key=lambda c: c["sim_corr"])
        for name, c in [("best_by_sim", best), ("source", src)]:
            out[name].append((c["c_f1"], c["c_auroc"]))
        out["median_gen"].append((float(np.nanmedian([c["c_f1"] for c in gens])), float(np.nanmedian([c["c_auroc"] for c in gens]))))
        pts = [(c["sim_corr"], c["c_auroc"]) for c in r["cands"] if not np.isnan(c["c_auroc"])]
        if len(pts) >= 3:
            out["rho"].append(spearmanr(*zip(*pts)).statistic)
    print(f"{len(rows)} neuron-poles; independent check = contrastive generation through Qwen3-8B")
    for k in ["best_by_sim", "median_gen", "source"]:
        v = np.array(out[k], dtype=float)
        print(f"  {k:12s} contrastive F1 {np.nanmean(v[:, 0]):.3f}  AUROC {np.nanmean(v[:, 1]):.3f}")
    print(f"  within-item Spearman(sim_corr, contrastive AUROC) = {np.nanmean(out['rho']):.3f} (n={len(out['rho'])})")


if __name__ == "__main__" and len(sys.argv) > 2 and sys.argv[1] == "--summarize":
    summarize(sys.argv[2])
