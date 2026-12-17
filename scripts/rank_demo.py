"""The product view: for neurons with many explanations, rank every explanation with the proposed scores.

ACTIVATION labels -> sim_corr on the label's pole (BOTH: better pole), with a null percentile against
                     N labels of other neurons scored on the same neuron-pole.
STEERING labels   -> logit_fit on the label's pole tokens, with the same kind of null percentile.
Also prints what the legacy protocol (pole ignored, top-20 + near-zero + decoys) would have given.
Writes results/rank_demo.md.

usage: python scripts/rank_demo.py --sim qwen3-4b-it --judge qwen3-4b-it --null 8
"""

import argparse
import json
import random
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from nscore.examples import scoring_set  # noqa: E402
from nscore.legacy import legacy_metrics, legacy_set  # noqa: E402
from nscore.metrics import sim_metrics  # noqa: E402
from nscore.models import resolve  # noqa: E402
from nscore.scorers.output import p_yes  # noqa: E402
from nscore.scorers.simulation import simulate  # noqa: E402
from scripts.run_matching import cached_sim, items_from  # noqa: E402
from scripts.run_output import labels as output_labels  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sim", default="qwen3-4b-it")
    ap.add_argument("--judge", default="qwen3-4b-it")
    ap.add_argument("--null", type=int, default=8)
    ap.add_argument("--min-expl", type=int, default=4)
    ap.add_argument("--placeholder", default="unknown")
    args = ap.parse_args()
    sim_path, judge_path = resolve(args.sim), resolve(args.judge)
    PH = {} if args.placeholder == "unknown" else {"ph": args.placeholder}
    rows = [json.loads(l) for l in open(ROOT / "data" / "neurons.jsonl")]
    act_pool = items_from(rows)
    out_pool = [l for l in output_labels(rows) if l["aspect"] == "STEERING"]
    rng = random.Random(0)
    lines = ["# Ranked explanations for sample neurons\n", f"Simulator `{args.sim}`, judge `{args.judge}`, null = {args.null} labels of other neurons scored on the same neuron-pole.", "`pct` = fraction of null labels this label beats (0.5 = indistinguishable from an unrelated label).", "`legacy` = legacy-protocol AUROC (pole ignored; top-20 vs near-zero + decoys), shown for contrast.\n"]
    for r in rows:
        if len(r["explanations"]) < args.min_expl:
            continue
        L, I = r["layer"], r["index"]
        lines.append(f"\n## qwen3-8b / {L} / {I}\n")
        lines.append(f"top + tokens: `{' '.join((r['pos_str'] or [])[:8])}` · top − tokens: `{' '.join((r['neg_str'] or [])[:8])}`\n")
        lines.append("| aspect | pole | source | explanation | score | pct | legacy |")
        lines.append("|---|---|---|---|---|---|---|")
        table = []
        own_act = {it["id"]: it for it in act_pool if (it["layer"], it["index"]) == (L, I)}
        for e in r["explanations"]:
            if e["id"] in own_act:
                it = own_act[e["id"]]
                poles = ["POSITIVE", "NEGATIVE"] if it["pole"] == "BOTH" else [it["pole"]]
                nulls = rng.sample([o for o in act_pool if (o["layer"], o["index"]) != (L, I)], args.null)

                def sc(text, pole):
                    exs = scoring_set("qwen3-8b", L, I, pole)
                    key = {"sim": args.sim, "fs": 1, "text": text, "n": [L, I, pole], "set": "v1", **PH}
                    return sim_metrics(cached_sim(key, lambda: simulate(text, exs, sim_path, placeholder=args.placeholder)))["sim_corr"]

                best_pole = max(poles, key=lambda p: sc(it["text"], p))
                s = sc(it["text"], best_pole)
                null = np.array([sc(o["text"], best_pole) for o in nulls])
                lex = legacy_set("qwen3-8b", L, I, it["type"])
                lkey = {"sim": args.sim, "fs": 1, "text": it["text"], "n": [L, I, it["type"] == "np_min-act-logits"], "set": "legacy", **PH}
                leg = legacy_metrics(cached_sim(lkey, lambda: simulate(it["text"], lex, sim_path, placeholder=args.placeholder)))["legacy_auroc"]
                table.append(("ACTIVATION", best_pole, e["typeName"], e["description"], s, float((s > null).mean()), leg))
            elif e["aspect"] == "STEERING" and e["pole"] in ("POSITIVE", "NEGATIVE", "BOTH"):
                poles = ["POSITIVE", "NEGATIVE"] if e["pole"] == "BOTH" else [e["pole"]]
                toks = {"POSITIVE": r["pos_str"] or [], "NEGATIVE": r["neg_str"] or []}
                best_pole = max(poles, key=lambda p: p_yes(judge_path, e["description"], toks[p]))
                s = p_yes(judge_path, e["description"], toks[best_pole])
                null = np.array([p_yes(judge_path, o["text"], toks[best_pole]) for o in rng.sample([o for o in out_pool if (o["layer"], o["index"]) != (L, I)], args.null)])
                table.append(("STEERING", best_pole, e["typeName"], e["description"], s, float((s > null).mean() + 0.5 * (s == null).mean()), float("nan")))
        table.sort(key=lambda t: (t[0], -t[5], -t[4]))
        for a, p, src, d, s, pct, leg in table:
            d = d.replace("|", "/").replace("\n", " ")
            lines.append(f"| {a} | {p} | {src} | {d[:110]} | {s:.3f} | {pct:.2f} | {'' if np.isnan(leg) else f'{leg:.2f}'} |")
        print(f"done {L}/{I}", file=sys.stderr)
    (ROOT / "results" / "rank_demo.md").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
