"""Steering-token evidence for STEERING labels (output side).

Neuronpedia's promoted tokens (`pos_str` / `neg_str`) are the neuron's output vector read through the
unembedding (logit lens). Anthropic (2026, part 1) note that such reads are often incoherent before the last
layers. Closer to what a STEERING label claims: the tokens the model actually writes more of when the pole is
pushed (Gur-Arieh et al. 2025 "TokenChange").

For each neuron pole: overwrite the neuron's activation at every position of 16 neutral prompts with
sign(pole) * scale, choosing the smallest scale on a doubling ladder that moves the next-token distribution by
mean KL >= 0.25 nats (matched-KL steering). The steered tokens are the 15 tokens that rise most: mean log-prob lift over
positions, among tokens with mean steered probability >= 1e-4.

Then the same matching meta-eval as scripts/run_output.py (own label vs 4 other labels of the same aspect,
same seed), judged on (a) logit-lens tokens, (b) steered tokens, (c) both lists.

usage: python scripts/run_steer_tokens.py [--n 80]
"""

import argparse
import json
import pickle
import random
import sys
import time
from pathlib import Path

import mlx.core as mx
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from nscore.data import fetch_dashboard  # noqa: E402
from nscore.models import resolve  # noqa: E402
from nscore.scorers.output import p_yes  # noqa: E402
from nscore.subject import Subject, kl_per_position  # noqa: E402
from scripts.run_output import labels  # noqa: E402

CACHE = ROOT / "data" / "cache" / "steer"
PROMPTS = [
    "The", "In this article, we will", "She looked at the", "Here is a short list of", "def main():\n    ",
    "我们今天", "The results show that the", "Once upon a time, there was a", "Q: What is the best way to",
    "| Name | Value |\n|---|---|\n|", "According to the report,", "I think the most important",
    "The museum opened in", "Ingredients:\n-", "He said, \"", "La ciudad de",
]


def steered_tokens(subj, layer, index, pole, k=15, target_kl=0.25):
    p = CACHE / f"{layer}_{index}_{pole}.pkl"
    if p.exists():
        return pickle.loads(p.read_bytes())
    st = fetch_dashboard("qwen3-8b", layer, index)["stats"]
    base = abs(st["max"] if pole == "POSITIVE" else st["min"]) or 1.0
    sign = 1.0 if pole == "POSITIVE" else -1.0
    ids = [subj.encode(t) for t in PROMPTS]
    clean = [subj.logprobs(x, layer, index)[0] for x in ids]
    chosen = None
    for mult in (1, 2, 4, 8, 16, 32):
        val = sign * base * mult
        lps = [subj.logprobs(x, layer, index, override=np.full(len(x), val, np.float32))[0] for x in ids]
        kl = float(np.mean(np.concatenate([kl_per_position(c, s) for c, s in zip(clean, lps)])))
        chosen = (mult, kl, lps)
        if kl >= target_kl:
            break
    mult, kl, lps = chosen
    # rank tokens by mean log-prob lift over positions, among tokens the steered model gives non-negligible
    # mass (mean p >= 1e-4): KL-contribution weighting favours already-likely tokens ("the", "|").
    lift, mass = None, None
    for c, s in zip(clean, lps):
        d, m = (s - c).mean(0), mx.exp(s).mean(0)
        lift, mass = (d, m) if lift is None else (lift + d, mass + m)
    lift = np.array((lift / len(lps)).astype(mx.float32))
    mass = np.array((mass / len(lps)).astype(mx.float32))
    contrib = np.where(mass >= 1e-4, lift, -np.inf)
    top = np.argsort(-contrib)[: k * 3]
    toks = []
    for t in top:
        s = subj.tok.decode([int(t)])
        if s.strip() and s not in toks:
            toks.append(s)
        if len(toks) == k:
            break
    out = {"tokens": toks, "mult": mult, "kl": kl}
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_bytes(pickle.dumps(out))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--judge", default="qwen3-4b-it")
    ap.add_argument("--k", type=int, default=4)
    ap.add_argument("--n", type=int, default=80)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    rows = [json.loads(l) for l in open(ROOT / "data" / "neurons.jsonl")]
    labs = labels(rows)
    rng = random.Random(args.seed)
    rng.shuffle(labs)
    plan = []
    for lab in labs[: args.n]:
        same_aspect = [o for o in labs if o["aspect"] == lab["aspect"] and (o["layer"], o["index"]) != (lab["layer"], lab["index"])]
        plan.append((lab, rng.sample(same_aspect, args.k)))
    # phase 1: steered tokens (subject model)
    subj = Subject(resolve("qwen3-8b-8bit"))
    t0 = time.time()
    steer = {}
    for lab, _ in plan:
        for pole in (["POSITIVE", "NEGATIVE"] if lab["pole"] == "BOTH" else ["POSITIVE", "NEGATIVE"]):
            key = (lab["layer"], lab["index"], pole)
            if key not in steer:
                steer[key] = steered_tokens(subj, *key)
                print(f"{time.time() - t0:.0f}s {key} x{steer[key]['mult']} kl={steer[key]['kl']:.2f} {steer[key]['tokens'][:10]}", file=sys.stderr)
    del subj
    # phase 2: judge
    path = resolve(args.judge)
    out = (ROOT / "results" / f"steer_tokens_{args.judge}.jsonl").open("w")
    for lab, others in plan:
        poles = ["POSITIVE", "NEGATIVE"] if lab["pole"] == "BOTH" else [lab["pole"]]
        opp = {"POSITIVE": "NEGATIVE", "NEGATIVE": "POSITIVE"}
        lens = {"POSITIVE": lab["pos"], "NEGATIVE": lab["neg"]}
        st = {p: steer[(lab["layer"], lab["index"], p)]["tokens"] for p in ("POSITIVE", "NEGATIVE")}
        ev = {"lens": lambda p: lens[p], "steer": lambda p: st[p], "both": lambda p: st[p][:10] + [t for t in lens[p] if t not in st[p]][:10]}
        rec = {**{k: lab[k] for k in ("layer", "index", "pole", "aspect", "type", "text")}, "steer_tokens": st}
        for name, f in ev.items():
            def s(text):
                return max(p_yes(path, text, f(p)) for p in poles)
            rec[name] = {"own": s(lab["text"]), "others": [s(o["text"]) for o in others],
                         "wrong_pole": p_yes(path, lab["text"], f(opp[lab["pole"]])) if lab["pole"] != "BOTH" else None}
        out.write(json.dumps(rec, ensure_ascii=False) + "\n")
        out.flush()
        print(lab["aspect"], lab["text"][:40], {n: round(rec[n]["own"], 3) for n in ev}, file=sys.stderr)


if __name__ == "__main__":
    main()
