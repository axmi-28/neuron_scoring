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

**Where it runs.** The autointerp server, next to the embedding model, as
`POST /v1/score/simulation-logprob`. It needs a model server that returns prompt logprobs, which
OpenRouter does not (that is why the Eleuther scorers run with `log_prob=False` today). vLLM with
`prompt_logprobs=10` or HF `transformers` both work; `nscore/llm.py` is the MLX equivalent.
Reference request/response models: `integration/autointerp_schemas.py`.

**Cost.** ~9–10k prompt tokens per explanation (53 examples × 33 tokens × ~4.5 tokens/row + 7 prompt
headers). Qwen3-1.7B on an Apple M5: ~2.3 s. On a single L4/A10 with vLLM a 4B model prefills ≥10k tok/s,
so ≈1 s per explanation; all ~1.1M labels on Qwen3-8B ≈ 300 GPU-hours, so score lazily (on first view /
on request) and cache. Two easy 2–3× savings: drop the "unknown\n" placeholder rows to a single token,
and share one prompt across the K null labels by putting the explanation last (needs a format that
re-lists only candidate tokens).

## Step 2 — `np_logit_fit` (output side, for STEERING labels)

Judge model sees the pole's top 15 promoted tokens (`pos_str` / `neg_str`, already on the Neuron row) and
the label; score = P(Yes). ~300 prompt tokens, one forward pass. Shown with `lift` over the same label on
K other neurons' token lists. Personas-style labels (“Student”, from steering + “Who are you?”) fit token
lists worse; a steering judge (Gur-Arieh et al. 2025: steer at matched KL, judge picks the steered set
among random-neuron sets) is the faithful version and can use the inference server's steering endpoint.

## Step 3 — calibration so scores are comparable across neurons and score types

Raw `sim_corr` depends on the neuron (density, how predictable firing size is). Report a **null
percentile**: the fraction of labels written for *other* neurons that score lower on this neuron-pole.
Cheapest version: a per-(model, layer, pole) table of the null distribution, estimated once from random
(label, neuron) pairs, so each new score costs nothing extra. This is the number to sort by when labels
were scored by different score types.

## Step 4 — reference scorers (offline, to validate the cheap ones)

- `np_contrast` (Tier 2): generator writes positives + near-miss texts from the label; the inference
  server returns activations (`/api/activation/new`). Scores: hit rate, FPR, F1, AUROC.
- `np_kl_recovery` (Tier 3, Goodfire-style): patch simulated activations into the subject model on
  held-out passages; fraction of zero-ablation KL restored, divided by the 10-level perfect-reader ceiling.
  Needs a custom inference route that overrides one neuron's activation with given per-token values.

## UI: "sort by best"

Within a neuron, sort explanations by the null percentile of the aspect-appropriate score
(ACTIVATION → `np_sim_logprob`, STEERING → `np_logit_fit`), and show the two aspects in separate columns
rather than one mixed list; label each row with the pole it was scored on.
