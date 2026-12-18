# neuron_scoring

Drafts for **scoring neuron explanations on Neuronpedia**: given ~10 explanations of the same MLP neuron
from ~10 sources (neuron-lens, Model Mapper, Neuron Persona Library, Neuronpedia's own `np_*`, ...),
sort them by a score that is cheap, honest about what each label claims, and validated.

Everything here runs on public Neuronpedia data (neuron dashboards at `dashboards.neuronpedia.org/v2`
and the `/api/feature` endpoint) with small open-weights models on a laptop (MLX). No API keys needed.

## TL;DR

1. **The current scorers mis-handle most neuron labels.** On 110 random Qwen3-8B neurons, 43% of
   explanations describe the NEGATIVE pole and 57% describe STEERING effects, but the score route only
   flips sign for `np_min-act-logits` and grades every label against the positive top activations. 55% of
   neurons have no "near-zero" examples, so detection negatives are just 5 fixed decoy texts.
   → `integration/webapp-pole-aspect.patch` (12 lines) fixes pole/aspect routing.
2. **Proposed cheap scorer: pole-aware simulation on stratified, held-out dashboard examples**, read from
   logprobs (no generation, no subject model). With a 4-bit Qwen3-4B simulator:
   - *example-level* (`exl_auprc`, one 0–9 rating per example, ~2 s per label, works on any chat API with
     top-20 logprobs): picks a neuron's own label over 4 labels of other neurons 88–94% of the time (two
     samples of 40 labels; numbers here are ±0.07), and its raw
     score is comparable across neurons;
   - *token-level* (`token_auprc`, needs prompt logprobs): best at penalizing over-broad labels (0.89);
   - their z-mean: matching 0.96 (top-1 0.93), broader / narrower / wrong pole 0.84 / 0.82 / 0.97;
   - the example-level format holds up with a 1.7B simulator (matching 0.925, vs. 0.825 token-level), so the
     cheapest model that exposes logprobs is likely enough.
   Neuronpedia's current example selection with the same simulator: matching 0.81, NEGATIVE-pole labels 0.70,
   over-broad labels at chance (0.53). The two simulators have opposite biases (token-level can't beat a bare
   token list; example-level is softer on keyword stuffing), hence the ensemble.
3. **Make scores comparable and honest**: z-score against 3 labels of other neurons scored on the same neuron
   (pooled separability 0.72 → 0.87), show statistically tied labels as one tier (paired bootstrap: ordered
   pairs are 97.5% right), and flag dead neurons (3.6% of neurons; some carry labels anyway).
   `nscore/pipeline.py::rank_neuron` does all of this in one call.
4. **For STEERING labels: `logit_fit`**, a one-forward-pass judge of whether the pole's promoted tokens
   fit the label, reported against a null of other neurons' tokens.
5. **Validated with meta-evaluations** that need no human labels: matching (own label vs. other neurons'
   labels), sanity variants (broader / narrower / wrong pole / paraphrase), agreement with a
   Goodfire-style KL-recovery reference, and contrastive generation run through the real subject model.

6. **Second pass (RESULTS §17–19, docs/FUNDAMENTALS.md): what the scores actually measure.**
   - A token-level score blends detection, localization and magnitude; labels carry *no* information about
     magnitude (own > other 0.51), and a label-free rule that predicts the window's peak position beats every
     label on raw token correlation (0.34 vs 0.10), because windows are cut around the peak. Random-offset
     windows close that shortcut at no cost to the LLM simulator.
   - **False gloss** (right words, wrong meaning): token-level scores can't tell them apart (0.55–0.58);
     example-level can (0.76–0.84). The headline should be the example-level score.
   - **Stability**: across split halves of the examples, the example-level score keeps the same top label 78%
     of the time; Neuronpedia's current selection 43%.
   - **Diagnostics** shown next to the rank: coverage of strong firings and false alarms on quiet / opposite-pole
     texts (`label_diagnostics`); they catch narrow and wrong-pole labels.
   - **Steered tokens** (what the model writes when the pole is pushed) rank STEERING labels no better than the
     stored logit-lens tokens (0.81 vs 0.80): keep `logit_fit` on stored tokens.

Overview of the current state and the plan (for Neuronpedia): [Scoring neuron explanations on Neuronpedia](https://claude.ai/artifact/7NsmwH3CYC1K7iJjghdL6c) (private draft); dashboard mockup: [Scored neuron label mockups](https://claude.ai/artifact/DQSNunFPbQwLebmT2v9ynx).

See **[docs/RESULTS.md](docs/RESULTS.md)** for numbers, **[docs/DESIGN.md](docs/DESIGN.md)** for the audit and
proposal, **[docs/LITERATURE.md](docs/LITERATURE.md)** for related work, **[docs/INTEGRATION.md](docs/INTEGRATION.md)**
for how this would land in Neuronpedia, and **[docs/LOG.md](docs/LOG.md)** for the work log.

## Layout

```
nscore/
  data.py              Neuronpedia dashboards + explanations (cached), pole-oriented examples
  examples.py          stratified, held-out scoring sets per pole
  legacy.py            replica of Neuronpedia's current example selection + metric (for comparison)
  llm.py               MLX backend: slot logprobs (no generation) + generation
  metrics.py           correlation / AUPRC / AUROC / balanced accuracy / permutation falsifier
  calibrate.py         per-neuron null calibration (z / percentile vs. other neurons' labels)
  augment.py           Tier 1.5: label-independent related + sibling-topic texts, run through the subject
  subject.py           read/overwrite one MLP neuron in the subject model (Qwen3-8B, MLX 8-bit)
  scorers/
    simulation.py      Tier 1: all-at-once logprob simulation (0-9 per token; placeholder unknown/zero/self)
                       + simulate_examples: one 0-9 rating per example, prefix KV-cached (cheapest, API-friendly)
    listwise.py        all labels of a neuron in one prompt, letter logprobs (relative only)
    output.py          logit_fit for STEERING labels
    contrastive.py     Tier 2: generate positives / near-misses, run the subject model
    substitution.py    Tier 3: KL recovery (simulated activations patched in) with perfect-reader ceiling
scripts/
  build_dataset.py     sample neurons -> data/neurons.jsonl
  run_matching.py      meta-eval: own vs. other neurons' labels (proposed vs. legacy protocol)
  make_variants.py     broader / narrower / paraphrase variants of labels
  run_sanity.py        meta-eval: sanity variants + wrong pole
  run_output.py        meta-eval for logit_fit
  run_contrastive.py   Tier 2 eval;  run_kl.py  Tier 3 reference;  build_aug.py  Tier 1.5 sets
  run_listwise.py      listwise judge on matching + sanity
  run_select.py        Goodhart check: pick the best of N generated labels by the cheap score, verify with Tier 2
  rank_demo.py         the product view: rank every label of a neuron
  analyze_controls.py  decomposition, explanation-free rule, split-half stability, recall/false alarms
  run_gloss_offset.py  false-gloss test + random-offset windows;  run_steer_tokens.py  steered-token evidence
  build_mockup.py      data for mockup/ (dashboard mockup page)
  analyze_*.py         matching tables, budget/reliability, calibration, scorer ensembles
  make_tables.py       regenerate docs/RESULTS_TABLES.md
integration/           patch + reference endpoint for Neuronpedia
results/               raw jsonl outputs of every run
```

## Running

```bash
uv venv --python 3.12 .venv && uv pip install --python .venv/bin/python mlx mlx-lm numpy scipy scikit-learn pandas transformers huggingface_hub pytest
.venv/bin/python -m pytest -q tests                      # no models needed
.venv/bin/python scripts/build_dataset.py --n 100        # sample neurons + their Neuronpedia explanations
.venv/bin/python scripts/run_matching.py --sim qwen3-4b-it --n-items 40 --k 4              # token-level
.venv/bin/python scripts/run_matching.py --sim qwen3-4b-it --n-items 40 --k 4 --mode exl   # example-level
.venv/bin/python scripts/analyze_matching.py results/matching_qwen3-4b-it.jsonl
.venv/bin/python scripts/demo_pipeline.py --sim qwen3-4b-it 9/10358 24/2665               # rank all labels of a neuron
.venv/bin/python scripts/make_tables.py                  # regenerate docs/RESULTS_TABLES.md from results/
```

`scripts/queue_final.sh` is the exact sequence of the last batch of runs (one MLX process at a time; two
at once on a 26 GB laptop swaps).

Models (`nscore/models.py`): simulator `Qwen3-1.7B` or `mlx-community/Qwen3-4B-Instruct-2507-4bit`;
subject `mlx-community/Qwen3-8B-8bit` (reproduces dashboard activations, median window corr ≥ 0.975).
On a GPU server the same code maps onto vLLM / HF with `prompt_logprobs`; the example-level scorer also runs
on any OpenAI-compatible API (`integration/sim_exl_openai.ts`).

## Next steps

1. Run `exl` with a hosted frontier model on a few thousand labels (cost is ~53 one-token requests per label
   with a cached prefix) and check that the protocol comparisons hold at that scale.
2. A small human check: 100–200 pairwise "which label is better for this neuron" judgments, to validate the
   meta-evaluations themselves.
3. Gate ranking on neuron interpretability (Paulo & Belrose 2025 intruder detection, our permutation p, dead flag).
4. KL recovery with a frontier reader on a sample, as an offline audit of the cheap score.
5. Close the loop: generate candidate labels with a stronger explainer and keep the best by the cheap score
   (no Goodhart collapse at n = 12, RESULTS §14).

## Limitations

- One subject model (Qwen3-8B), 110 random neurons, 38–40 labels per meta-evaluation: differences under ~0.07
  are within noise. Labels are mostly from neuron-lens (the most common source on these neurons).
- Small local simulators (1.7B / 4B, 4-bit). Every protocol improved with the bigger one; absolute numbers will
  move with a frontier simulator, the comparisons between protocols are the point.
- The sanity variants (broader / narrower / paraphrase) were written by Qwen3-4B and assume the source label has
  the right granularity; the wrong-pole and other-neuron tests are the cleanest ground truth.
- KL recovery and contrastive generation were run on 12–15 neuron-poles only.
