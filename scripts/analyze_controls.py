"""Controls and stability from cached simulations (no new LLM calls).

1. Decomposition: a token-level simulation score blends detection (which texts fire), localization (which
   token in a firing text) and magnitude. We score each component separately and rerun the matching and
   sanity meta-evaluations per component.
2. Explanation-free rule: predict "fires" at the crop position of each example's sampled peak (the windows
   are cut around it), nothing else. Same metrics. A shortcut any reader could exploit (Chen 2026).
3. Split-half stability: resample half of each neuron's held-out examples, re-rank the 5 candidate labels
   (own + 4 others), and measure how often the two halves agree (van der Ben et al. 2026).
4. Precision / recall diagnostics on the sanity variants (example-level ratings).

usage: python scripts/analyze_controls.py [--sim qwen3-4b-it] > results/controls_qwen3-4b-it.md
"""

import argparse
import hashlib
import json
import pickle
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from nscore.examples import scoring_set  # noqa: E402
from nscore.metrics import auprc, auroc, firing_threshold, pearson  # noqa: E402
from nscore.scorers.simulation import crop_bounds  # noqa: E402
from scripts.run_matching import items_from  # noqa: E402

CACHE = ROOT / "data" / "cache" / "sim"


def load(key):
    h = hashlib.sha1(json.dumps(key, sort_keys=True).encode()).hexdigest()[:16]
    p = CACHE / f"{h}.pkl"
    return pickle.loads(p.read_bytes()) if p.exists() else None


# ---------- component metrics on a token-level SimOutput ----------

def components(sim, idx=None):
    """detection, localization, magnitude and the usual blended scores, optionally on a subset of examples."""
    idx = range(len(sim.true)) if idx is None else idx
    E = [sim.expected[i] for i in idx]
    T = [np.clip(sim.true[i], 0, None) for i in idx]
    S = [sim.sources[i] for i in idx]
    thr = firing_threshold([sim.true[i] for i in idx], S)
    ex_pred = np.array([e.max() for e in E])
    ex_true = np.array([t.max() for t in T])
    fires = ex_true >= thr
    loc_hit, loc_corr = [], []
    for e, t, f in zip(E, T, fires):
        if not f:
            continue
        loc_hit.append(float(np.argmax(e) == np.argmax(t) or t[np.argmax(e)] >= thr))
        if np.std(e) > 0 and np.std(t) > 0:
            loc_corr.append(pearson(e, t))
    ev, tr = np.concatenate(E), np.concatenate(T)
    return {
        "sim_corr": pearson(ev, tr),
        "token_auprc": auprc(ev, tr >= thr),
        "detection": auprc(ex_pred, fires),  # between texts (max over tokens)
        "localization": float(np.mean(loc_hit)) if loc_hit else float("nan"),  # within firing texts: top token fires
        "loc_corr": float(np.mean(loc_corr)) if loc_corr else float("nan"),
        "magnitude": pearson(ex_pred[fires], ex_true[fires]) if fires.sum() > 2 else float("nan"),
    }


def exl_score(sim, idx=None, metric="exl_auprc"):
    idx = range(len(sim.true)) if idx is None else idx
    pred = np.array([sim.expected[i][0] for i in idx])
    peak = np.array([max(sim.true[i].max(), 0) for i in idx])
    thr = firing_threshold([sim.true[i] for i in idx], [sim.sources[i] for i in idx])
    return auprc(pred, peak >= thr) if metric == "exl_auprc" else pearson(pred, peak)


def position_rule(layer, index, pole, before=24, after=8):
    """Explanation-free predictions: 1 at the crop position of the sampled peak, 0 elsewhere."""
    exs = scoring_set("qwen3-8b", layer, index, pole)
    out = []
    for ex in exs:
        lo, hi = crop_bounds(ex, before, after)
        p = ex.meta.get("peak")
        p = int(np.argmax(ex.acts)) if p is None or not (0 <= p < len(ex.acts)) else p
        v = np.zeros(hi - lo)
        v[p - lo] = 1.0
        out.append(v)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sim", default="qwen3-4b-it")
    ap.add_argument("--n-splits", type=int, default=50)
    a = ap.parse_args()
    sim = a.sim

    # ---------- matching rows -> groups of 5 candidates ----------
    tok_rows = [json.loads(l) for l in open(ROOT / "results" / f"matching_{sim}.jsonl")]
    exl_rows = {(r["item"], r["text"]): r for r in (json.loads(l) for l in open(ROOT / "results" / f"matching_{sim}_exl.jsonl"))}
    groups = defaultdict(list)
    miss = 0
    for r in tok_rows:
        pole = r["scored_pole"]
        tk = load({"sim": sim, "fs": 1, "text": r["text"], "n": [r["layer"], r["index"], pole], "set": "v1"})
        er = exl_rows.get((r["item"], r["text"]))
        ek = load({"sim": sim, "text": r["text"], "n": [r["layer"], r["index"], er["scored_pole"] if er else pole], "set": "v1", "mode": "exl"}) if er else None
        lk = load({"sim": sim, "fs": 1, "text": r["text"], "n": [r["layer"], r["index"], r["item_type"] == "np_min-act-logits"], "set": "legacy"})
        if tk is None:
            miss += 1
            continue
        groups[r["item"]].append({"kind": r["kind"], "text": r["text"], "tok": tk, "exl": ek, "leg": lk, "pole": pole, "L": r["layer"], "I": r["index"]})
    groups = {k: g for k, g in groups.items() if len(g) >= 3 and g[0]["kind"] == "own"}
    print(f"# Controls and stability ({sim}, cached simulations)\n")
    print(f"{len(groups)} matching items (own + up to 4 labels of other neurons); {miss} cache misses skipped.\n")

    # ---------- 1. decomposition: matching win rate per component ----------
    comps = ["sim_corr", "token_auprc", "detection", "localization", "loc_corr", "magnitude"]
    wins = defaultdict(list)
    levels = defaultdict(list)
    for g in groups.values():
        cs = [components(c["tok"]) for c in g]
        for m in comps:
            own = cs[0][m]
            for o in cs[1:]:
                if np.isnan(own) or np.isnan(o[m]):
                    continue
                wins[m].append(1.0 if own > o[m] else 0.5 if own == o[m] else 0.0)
            levels[m].append(own)
    print("## 1. What a token-level score is made of\n")
    print("Own label vs. other neurons' labels, same token-level simulations, each component scored on its own.\n")
    print("| component | what it asks | own > other (matching) | own label's median value |")
    print("|---|---|---|---|")
    desc = {"sim_corr": "blend (token Pearson)", "token_auprc": "blend (token AUPRC)", "detection": "which texts fire (max over tokens, AUPRC)",
            "localization": "in a firing text, is the top-predicted token a firing one", "loc_corr": "within-text Pearson, firing texts",
            "magnitude": "how strongly, among firing texts (Pearson)"}
    for m in comps:
        print(f"| `{m}` | {desc[m]} | {np.mean(wins[m]):.2f} (n={len(wins[m])}) | {np.nanmedian(levels[m]):.2f} |")

    # ---------- 2. explanation-free position rule ----------
    print("\n## 2. Explanation-free rule: predict the crop position of the sampled peak\n")
    pr = defaultdict(list)
    own_lv = defaultdict(list)
    beat = defaultdict(list)
    for g in groups.values():
        c = g[0]
        pos = position_rule(c["L"], c["I"], c["pole"])
        if len(pos) != len(c["tok"].true) or any(len(p) != len(t) for p, t in zip(pos, c["tok"].true)):
            continue
        fake = type(c["tok"])(expected=pos, p_fire=pos, true=c["tok"].true, sources=c["tok"].sources, n_prompt_tokens=0, seconds=0, mass=1)
        rc, oc = components(fake), components(c["tok"])
        for m in ("sim_corr", "token_auprc", "detection", "localization"):
            pr[m].append(rc[m])
            own_lv[m].append(oc[m])
            beat[m].append(float(oc[m] > rc[m]))
    print("Same windows, same thresholds. Detection is constant for this rule (every window gets one 1), so its AUPRC equals the firing base rate.\n")
    print("| metric | position rule (median) | own label (median) | own label beats the rule |")
    print("|---|---|---|---|")
    for m in pr:
        print(f"| `{m}` | {np.nanmedian(pr[m]):.2f} | {np.nanmedian(own_lv[m]):.2f} | {np.mean(beat[m]):.2f} (n={len(beat[m])}) |")

    # ---------- 3. split-half stability ----------
    print("\n## 3. Split-half stability of the within-neuron ranking\n")
    print(f"{a.n_splits} random half/half splits of each neuron-pole's held-out examples (stratified by source). For each split, the 5 candidate labels are ranked on each half. Reported: mean Spearman between the two halves' rankings, how often both halves put the same label first, and how often the own label is first on a half.\n")
    rng = np.random.default_rng(0)
    scorers = {
        "token `sim_corr`": lambda c, idx: components(c["tok"], idx)["sim_corr"],
        "token `token_auprc`": lambda c, idx: components(c["tok"], idx)["token_auprc"],
        "token detection only": lambda c, idx: components(c["tok"], idx)["detection"],
        "example-level `exl_auprc`": lambda c, idx: exl_score(c["exl"], idx) if c["exl"] is not None else float("nan"),
        "example-level `exl_corr`": lambda c, idx: exl_score(c["exl"], idx, "corr") if c["exl"] is not None else float("nan"),
    }
    res = defaultdict(lambda: defaultdict(list))
    for g in groups.values():
        srcs = [s.split(":")[0] for s in g[0]["tok"].sources]
        n = len(srcs)
        for _ in range(a.n_splits):
            A = []
            for s in set(srcs):
                ids = [i for i in range(n) if srcs[i] == s]
                rng.shuffle(ids)
                A += ids[: len(ids) // 2]
            B = [i for i in range(n) if i not in set(A)]
            for name, f in scorers.items():
                sa = np.array([f(c, A) for c in g])
                sb = np.array([f(c, B) for c in g])
                if np.isnan(sa).any() or np.isnan(sb).any():
                    continue
                rho = spearmanr(sa, sb).correlation
                res[name]["rho"].append(0.0 if np.isnan(rho) else rho)
                res[name]["top"].append(float(np.argmax(sa) == np.argmax(sb)))
                res[name]["own"].append((float(np.argmax(sa) == 0) + float(np.argmax(sb) == 0)) / 2)
        # legacy: different example set; split it too
        lg = [c["leg"] for c in g]
        if all(x is not None for x in lg):
            srcl = [s.split(":")[0] for s in lg[0].sources]
            nl = len(srcl)
            for _ in range(a.n_splits):
                A = []
                for s in set(srcl):
                    ids = [i for i in range(nl) if srcl[i] == s]
                    rng.shuffle(ids)
                    A += ids[: len(ids) // 2]
                B = [i for i in range(nl) if i not in set(A)]

                def lsc(x, idx):
                    p = np.array([x.p_fire[i].max() for i in idx])
                    t = np.array([x.sources[i] == "top" for i in idx])
                    return auroc(p, t) if 0 < t.sum() < len(t) else float("nan")

                sa = np.array([lsc(x, A) for x in lg])
                sb = np.array([lsc(x, B) for x in lg])
                if np.isnan(sa).any() or np.isnan(sb).any():
                    continue
                rho = spearmanr(sa, sb).correlation
                res["legacy selection, AUROC"]["rho"].append(0.0 if np.isnan(rho) else rho)
                res["legacy selection, AUROC"]["top"].append(float(np.argmax(sa) == np.argmax(sb)))
                res["legacy selection, AUROC"]["own"].append((float(np.argmax(sa) == 0) + float(np.argmax(sb) == 0)) / 2)
    print("| scorer | Spearman between halves | same label first on both halves | own label first (per half) |")
    print("|---|---|---|---|")
    for name, d in res.items():
        print(f"| {name} | {np.mean(d['rho']):.2f} | {np.mean(d['top']):.2f} | {np.mean(d['own']):.2f} |")

    # ---------- 4. precision / recall on sanity variants ----------
    print("\n## 4. Recall and false alarms on the sanity variants (example-level ratings)\n")
    rows = [json.loads(l) for l in open(ROOT / "data" / "neurons.jsonl")]
    by_id = {it["id"]: it for it in items_from(rows)}
    variants = [json.loads(l) for l in open(ROOT / "data" / "variants.jsonl")]
    OPP = {"POSITIVE": "NEGATIVE", "NEGATIVE": "POSITIVE"}
    pr_rows = defaultdict(lambda: defaultdict(list))
    cut = 4.5
    for v in variants:
        it = by_id.get(v["id"])
        if not it or it["pole"] == "BOTH":
            continue
        for kind in ("own", "broader", "narrower", "paraphrase", "wrong_pole"):
            text = v["text"] if kind in ("own", "wrong_pole") else v[kind]
            pole = OPP[it["pole"]] if kind == "wrong_pole" else it["pole"]
            s = load({"sim": sim, "text": text, "n": [it["layer"], it["index"], pole], "set": "v1", "mode": "exl"})
            if s is None:
                continue
            pred = np.array([e[0] for e in s.expected])
            peak = np.array([max(t.max(), 0) for t in s.true])
            fires = peak >= firing_threshold(s.true, s.sources)
            if fires.sum() == 0 or (~fires).sum() == 0:
                continue
            pr_rows[kind]["recall"].append(float((pred[fires] >= cut).mean()))
            pr_rows[kind]["fa"].append(float((pred[~fires] >= cut).mean()))
            pr_rows[kind]["fa_anti"].append(float((pred[[x.startswith("anti") for x in s.sources]] >= cut).mean()) if any(x.startswith("anti") for x in s.sources) else float("nan"))
            pr_rows[kind]["mean_fire"].append(float(pred[fires].mean()))
            pr_rows[kind]["mean_quiet"].append(float(pred[~fires].mean()))
    print(f"A label 'predicts firing' on a held-out text when its expected rating is ≥ {cut}. Firing = peak ≥ 0.3 × the median top peak of the pole.\n")
    print("| label | n | recall (firing texts rated ≥ 4.5) | false alarms (quiet texts rated ≥ 4.5) | false alarms on opposite-pole texts | mean rating, firing | mean rating, quiet |")
    print("|---|---|---|---|---|---|---|")
    for kind in ("own", "broader", "narrower", "paraphrase", "wrong_pole"):
        d = pr_rows[kind]
        if d["recall"]:
            print(f"| {kind} | {len(d['recall'])} | {np.mean(d['recall']):.2f} | {np.mean(d['fa']):.2f} | {np.nanmean(d['fa_anti']):.2f} | {np.mean(d['mean_fire']):.1f} | {np.mean(d['mean_quiet']):.1f} |")
    # paired: broader vs own
    if pr_rows["own"]["recall"] and pr_rows["broader"]["recall"] and len(pr_rows["own"]["recall"]) == len(pr_rows["broader"]["recall"]):
        o, b, nn = pr_rows["own"], pr_rows["broader"], pr_rows["narrower"]
        print(f"\nPaired: broader has more false alarms than own on {np.mean(np.array(b['fa']) > np.array(o['fa'])):.2f} of labels (ties {np.mean(np.array(b['fa']) == np.array(o['fa'])):.2f}); "
              f"narrower has lower recall than own on {np.mean(np.array(nn['recall']) < np.array(o['recall'])):.2f} (ties {np.mean(np.array(nn['recall']) == np.array(o['recall'])):.2f}).")


if __name__ == "__main__":
    main()
