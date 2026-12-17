# Integrating into Neuronpedia (draft)

Ordered from "merge today" to "research-grade".

## Step 0 — fix routing in the existing score route (no new scorer)

`integration/webapp-pole-aspect.patch` (against `apps/webapp/app/api/explanation/score/route.tsx`):
- flip examples when `explanation.pole === 'NEGATIVE'`, not only for `np_min-act-logits`
  (43% of labels on random Qwen3-8B neurons are NEGATIVE-pole external labels that are currently graded
  against the positive top activations);
- return 400 for `aspect === 'STEERING'` labels on activation-based scorers (57% of labels).
`BOTH` is left on the positive side; the new scorers score each pole and keep the better one.

## Step 1 — new score type `np_sim_logprob` (input side, Tier 1)

**What it does.** For one explanation and its pole, build the scoring set from the neuron dashboard
(`nscore/examples.py`): top ranks 13–24, every quantile band, 6 opposite-pole examples, each cropped to 24
tokens before / 8 after the peak. One prompt per 8 examples; a small instruct model reads, at every
token, the probability of the digits 0–9 (no generation). Score = Pearson correlation between E[level]
and the oriented, unnormalized true activation over all tokens (`sim_corr`); `token_auprc`, `ex_auprc`
go to `jsonDetails` with the per-token predictions so the existing score-detail dialog can show them.
Score of record (RESULTS §11–12): the mean of the null-calibrated z of `token_auprc` (this step) and of
`exl_auprc` (Step 1b): the two have opposite biases (lexical lists vs. keyword stuffing) and their mean is the
most balanced on every meta-evaluation (matching 0.96, broader / narrower / wrong pole 0.84 / 0.82 / 0.97).

**Where it runs.** The autointerp server, next to the embedding model, as
`POST /v1/score/simulation-logprob`. It needs a model server that returns prompt logprobs, which
OpenRouter does not (that is why the Eleuther scorers run with `log_prob=False` today). vLLM with
`prompt_logprobs=10` or HF `transformers` both work; `nscore/llm.py` is the MLX equivalent.
Reference request/response models and handler: `integration/autointerp_route.py`.

**Cost.** ~9–10k prompt tokens per explanation (53 examples × 33 tokens × ~4.5 tokens/row + 7 prompt
headers). Qwen3-4B 4-bit on an Apple M5: ~9 s; Qwen3-1.7B: ~2.3 s. On a single L4/A10 with vLLM a 4B model prefills ≥10k tok/s,
so ≈1 s per explanation; all ~1.1M labels on Qwen3-8B ≈ 300 GPU-hours, so score lazily (on first view /
on request) and cache. Two easy 2–3× savings: drop the "unknown\n" placeholder rows to a single token,
and share one prompt across the K null labels by putting the explanation last (needs a format that
re-lists only candidate tokens).

## Step 1b — API-only variant `np_sim_exl` (if no self-hosted model)

`integration/sim_exl_openai.ts` (Python reference `simulate_examples`): same examples, one request per
example that generates a single digit with `top_logprobs: 20`; score = Pearson(E[rating], true peak) over
the stratified held-out set. Works on OpenAI-compatible APIs that only return logprobs of generated tokens.
~53 requests × (~300 cached + ~45 new tokens) per explanation. Accuracy vs. the token-level version: §1 of
RESULTS (`exl`).

## Step 2 — `np_logit_fit` (output side, for STEERING labels)

Judge model sees the pole's top 15 promoted tokens (`pos_str` / `neg_str`, already on the Neuron row) and
the label; score = P(Yes). ~300 prompt tokens, one forward pass. Shown with `lift` over the same label on
K other neurons' token lists. Personas-style labels (“Student”, from steering + “Who are you?”) fit token
lists worse; a steering judge (Gur-Arieh et al. 2025: steer at matched KL, judge picks the steered set
among random-neuron sets) is the faithful version and can use the inference server's steering endpoint.

## Step 3 — calibration so scores are comparable across neurons and score types

Raw `sim_corr` depends on the neuron (density, how predictable firing size is): with one global threshold,
own-vs-unrelated separability is only 0.72 (4B). Score **3 fixed null labels per neuron-pole** (labels
written for other neurons, chosen by a seeded RNG so they are stable and cacheable) with the same scorer and
store `z = (raw − mean(null)) / std(null)`: separability rises to 0.87. The nulls are shared by every label of
the neuron, so the overhead is 3 simulations per neuron-pole, not per label. Sort and badge by `z`.

## Step 3b — ties and abstentions

- **Ties**: labels of one neuron are simulated on the same examples, so a paired bootstrap over examples
  (`paired_bootstrap`) gives P(A beats B) for free. Show adjacent labels with P < 0.9 as one tier: this
  orders 76% of pairs with 97.5% accuracy (vs. 90% when ordering everything).
- **Dead neurons**: `frac_gate_open == 0` and no top/bottom examples (4/110 random Qwen3-8B neurons; 2 still
  have labels). Return "dead neuron" instead of a score (`neuron_status`).
- **Not above chance**: report the permutation p (`permutation_p`, no extra LLM calls) and grey out labels
  with p > 0.05; with the 4B simulator half of the own labels pass, vs. 18% of unrelated ones.

`nscore/pipeline.py::rank_neuron` implements Steps 1–3b in one call (routing, pole choice, null z, tiers,
dead flag); `scripts/demo_pipeline.py` shows the output on sample neurons.

## Step 4 — reference scorers (offline, to validate the cheap ones)

- `np_contrast` (Tier 2): generator writes positives + near-miss texts from the label; the inference
  server returns activations (`/api/activation/new`). Scores: hit rate, FPR, F1, AUROC.
- `np_kl_recovery` (Tier 3, Goodfire-style): patch simulated activations into the subject model on
  held-out passages; fraction of zero-ablation KL restored, divided by the 10-level perfect-reader ceiling.
  Needs a custom inference route that overrides one neuron's activation with given per-token values.
  Measured here with a 4B reader it is **not** a usable reference (own beats unrelated labels in only 60% of
  pairs; the neuron, not the label, sets the number; RESULTS §5). Run it with a frontier-model reader on a
  sample, to audit the cheap score, never per label.

## UI: "sort by best"

Within a neuron, show four short lists: ACTIVATION × {positive pole, negative pole} and STEERING × {positive,
negative} (each label scored on the pole it claims; BOTH on its better pole). Within a list, sort by the
calibrated score `z` and draw labels in the same bootstrap tier as tied (no strict order between them). Grey
out labels whose permutation p > 0.05 or whose z < 0 ("not distinguishable from a label of another neuron"),
mark dead neurons, and optionally show the token-list baseline's score as a reference line.
`results/pipeline_demo_both.md` is what this looks like for 8 sample neurons.
