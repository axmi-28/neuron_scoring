# Scoring neuron explanations on Neuronpedia: audit and proposal (draft)

Goal (from Johnny): instead of showing a list of ~10 explanations from ~10 sources for a neuron,
sort them reliably by a **"best score"**, cheaply enough to run on Neuronpedia at scale.

This doc has three parts: (1) what the current scorers do and where they go wrong for *neurons*
specifically, (2) a proposed scoring stack, ordered by cost, and (3) how we decide whether a scorer
is any good (meta-evaluation), which is the part most autointerp work skips.

---

## 1. Audit of the current pipeline (as of neuronpedia `main` @ 0110f6a, 2026-12-16)

Scorers wired into `POST /api/explanation/score`: `recall_alt` (OpenRouter LLM, per-example yes/no),
`eleuther_fuzz` / `eleuther_recall` / `eleuther_embedding` (the `apps/autointerp` server wrapping the
old `sae_auto_interp`), and `jev_detection` / `jev_fuzz` / `jev_score` (TypeSafe's Jev, one request).
All of them read the same examples, chosen by `selectScoringActivations`: the top 20 deduplicated
examples (each rescaled so *its own* max is 10) plus up to 5 "zero" examples, plus 7 fixed decoy texts.

Measured on 110 random Qwen3-8B neurons (277 explanations, `data/neurons.jsonl`):

| # | Issue | Evidence | Effect on ranking |
|---|---|---|---|
| A1 | **Pole is ignored for external labels.** Examples are sign-flipped only when `typeName == np_min-act-logits`. | 118/277 (43%) of explanations have `pole = NEGATIVE` (neuron-lens, modelmapper, personas). | A correct NEGATIVE-pole label ("wine" on qwen3-8b/9/10358) is scored against the *positive* top examples ("tea and coffee") and gets a low score. |
| A2 | **Aspect is ignored.** STEERING labels (what the neuron *writes*) are scored as if they described what makes it fire. | 159/277 (57%) of explanations are `aspect = STEERING`. | Category error; STEERING labels should get an output-side score or none. |
| A3 | **Negatives barely exist for neurons.** "Zero" examples are those whose every token is <1% of max abs activation; dense SwiGLU neurons rarely qualify. | 61/110 (55%) neurons have **0** such examples among their dashboard examples; detection then rests on the 7 fixed decoys. | Detection/fuzz reduce to "does the label match the top examples more than sports news / biology text?" Broad labels win. |
| A4 | **Metric fails the too-broad sanity check.** Value = balanced accuracy (detection/fuzz) or AUROC (embedding). | Oikarinen et al. 2025: balanced accuracy and AUC fail the Extra-Labels test; recall-heavy designs reward over-broad explanations. | "Words related to food and drink" ≥ "wine" even when the neuron is wine-specific. |
| A5 | **In-sample scoring.** Scored on the same top examples that `np_*` explainers were shown; external sources used other corpora. | — | Systematically favors Neuronpedia's own explanation types over external ones when comparing across sources. |
| A6 | **Per-example normalization.** Each example is rescaled to max 10. | `values * 10 / activation.maxValue` | Destroys magnitude; a weak example looks as strong as the top one. Matters as soon as non-top examples are included. |
| A7 | **No null / calibration.** Score values are not comparable across neurons or scorer types (what does an unrelated explanation get on this neuron?). | — | "Sort by best score" across score types is meaningless; within a type it is noisy. |

A1–A3 are bugs/limitations that can be fixed in the webapp without any new research. A4–A7 need a
different scorer design.

---

## 2. Proposed scoring stack

Principles:
1. **Score poles, not neurons** (Goodfire). Orient the activations so the explained pole is positive;
   `BOTH` = score each pole and take the better (or the mean, to reward labels that cover both).
2. **Score aspect-appropriately.** ACTIVATION → input-side scores. STEERING → output-side scores.
3. **Held-out, stratified evidence**: use the dashboard's quantile *bands* and non-top examples, not only
   the top-k the explainer saw. Keep raw activation magnitudes (normalize per neuron, not per example).
4. **Use metrics that pass both sanity tests**: Pearson correlation over a stratified sample, AUPRC, F1.
5. **Report against a null**: every score is shown with the distribution of the same score for
   explanations of *other* neurons on this neuron ("lift" / percentile). This makes scores comparable.
6. **Prefer logprob-based simulation with a small open model** over generated yes/no answers: one forward
   pass gives a full per-token prediction with calibrated probabilities, and it can be self-hosted.

### Tier 1 – cheap, no subject model: *logprob simulation* (`nscore/scorers/simulation.py`)
One prompt per example: the explanation, then the text with every token followed by a slot. A single
forward pass of a small instruct model (Qwen3-4B/8B) reads the probability of the level tokens `0..9`
at each slot ("all at once", Bills et al.). From the per-token distribution we derive:
- `sim_corr`: Pearson correlation between E[level] and the true (oriented) activation, pooled over all
  tokens of a stratified sample (top + bands + opposite-pole examples).
- `sim_auprc`: token-level AUPRC for "fires above the pole's p99.9" using P(level ≥ 5) as the score.
- `det_auprc`: example-level detection: max over tokens, AUPRC of top/high-band examples vs.
  low-band + opposite-pole + other-neuron (hard) negatives.
Cost: ~N examples × ~80 tokens of prefill on a 4B model; no generation, no API.

### Tier 2 – needs the subject model's forward pass: *contrastive generation* (`contrastive.py`)
An LLM writes k texts that should fire the pole according to the explanation and k "near-miss"
texts that share surface features but should not (Huang et al. 2023; Gur-Arieh et al. 2025; Andy's
suggestion). Run the subject model; score = AUROC/AUPRC of max activation (pos vs. near-miss), plus
`hit_rate`: fraction of positives whose peak exceeds the neuron's natural p99.9. Tests whether the
explanation is *sufficient* out-of-distribution, which top-k scoring cannot. Neuronpedia already has the
inference server to run arbitrary text through hosted models (`/api/activation/new`).

### Tier 3 – reference standard: *KL recovery* (`substitution.py`)
Goodfire-style: on held-out passages, replace the pole's activations with simulated ones
(level → per-neuron mean activation lookup), and measure the fraction of zero-ablation KL damage
restored, normalized by a "perfect 10-level reader" ceiling. Uses the Tier-1 simulator's outputs,
so it only adds 2 forward passes of the subject model per passage. Used to *validate* the cheap tiers.

### Output side (STEERING labels) (`output.py`)
- `logit_fit` (cheap): simulator probability that the pole's top promoted tokens (`pos_str`/`neg_str`)
  are explained by the label, vs. the null of other neurons' labels.
- `steer_judge` (moderate): steer the pole at a matched KL, generate, and have a judge pick which of
  {this neuron, 2 random neurons} matches the label (Gur-Arieh et al. 2025).

---

## 3. Meta-evaluation: how we know a scorer is good

Without ground truth, a scorer is good if it (a) prefers the right explanation, (b) penalizes the known
failure modes, (c) agrees with the expensive reference, (d) is stable, and (e) is cheap.

| Test | Construction | Pass criterion |
|---|---|---|
| **Matching** | Score each explanation on its own neuron vs. on distractor neurons; and score each neuron's own explanation vs. explanations of other neurons. | `P(score(e_i, n_i) > score(e_j, n_i))` high. The second form is exactly the "rank explanations for a neuron" use case. |
| **Too broad** | Replace the explanation with a generalization (LLM-written hypernym, e.g. "wine" → "food and drink") | Score drops (Extra-Labels analog). |
| **Too narrow** | Replace with a strict sub-case (e.g. "the word 'Bordeaux'") | Score drops (Missing-Labels analog). |
| **Wrong pole** | Score the label of the opposite pole | Score drops. |
| **Agreement** | Spearman between cheap score and KL recovery across explanations | High. |
| **Reliability** | Split-half over example resamples | High test–retest correlation. |
| **Cost** | Tokens processed / forward passes per explanation | Low. |

Results go in `docs/RESULTS.md`.

---

## 4. What number should go up? (conceptual notes)

A neuron explanation is a compressed *predictor*. The question is what it should predict, over which
distribution, and with what loss. Choices we made, and why:

1. **Predict the pole, not the neuron.** A SwiGLU neuron's two signs read different features and write
   (roughly) opposite directions; on our 110 random Qwen3-8B neurons the negative tail is as large as the
   positive one (median |min|/max = 0.96). A label that is right about one pole and silent about the other is
   a good label for that pole. Scoring "the neuron" forces labels to cover both or be penalized at random.
2. **Predict *where* it fires before *how much*.** Goodfire report that text features explain ~14% of the
   variance in firing size (gate inputs 59%). Pearson correlation over all tokens mixes both; AUPRC on
   "fires above 30% of a typical peak" isolates *where*. We report both; magnitude-free AUPRC is the more
   honest target for a one-line label, correlation is the better target for a simulator-in-the-loop (KL).
3. **The distribution is the whole game.** Top-only samples measure recall (does the label cover the
   strongest firings?) and reward over-broad labels; uniform-random samples are ~all zeros for sparse poles
   and measure nothing. Stratified samples over activation quantiles, plus label-independent hard negatives
   (sibling topics that do not fire), are what make "too broad" and "too narrow" both cost points. The
   held-out part matters too: an explainer that saw the top-12 should not be graded on them.
4. **Input vs. output.** ACTIVATION labels predict the input→activation map; STEERING labels predict the
   activation→behavior map. Neither score says anything about the other, so the UI should keep them apart.
   KL recovery is the bridge: it asks whether the *input* description reproduces the neuron's *output*
   effect, weighting tokens by how much they matter downstream (a description that gets the high-damage
   firings right beats one that gets many harmless low firings right).
5. **Always against a null.** Raw scores mean little across neurons (dense vs. sparse poles, easy vs. hard
   to simulate). "Better than labels written for other neurons, on this neuron" is interpretable everywhere
   and is what Model Mapper's exam and neuron-lens's blind catalog already do.
6. **A cheap score is a proxy for an expensive one.** The right way to choose the cheap score is the one we
   use here: pick the reference (KL recovery, contrastive generation), then pick the cheapest scorer whose
   rankings agree with it, and report the agreement.
