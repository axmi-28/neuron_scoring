# Literature: how neuron / feature explanations get scored

Short, opinionated notes on what each line of work measures and what it implies for a cheap
Neuronpedia scorer. Dates are as reported by the sources.

## The families of scorers

| Family | Question it answers | Cost per explanation | Main failure mode |
|---|---|---|---|
| **Simulation – correlation** (Bills et al. 2023, OpenAI) | Can an LLM predict per-token activations from the text of the explanation? Score = Pearson(sim, true). | 1 LLM call per example (or 1 for "all at once" with logprobs) | Dominated by sampling: top-only examples reward recall; top+random ("T&R") fails the too-generic test (Oikarinen et al.) |
| **Simulation – causal / KL recovery** (Goodfire 2026, "Neurons as an Interpretable Basis"; ablation scoring in Bills et al.) | If we replace the neuron's activations with the simulated ones, how much of the zero-ablation KL damage is restored? | Simulation + 2 forward passes of the subject model per passage | Needs the subject model; ceiling depends on discretization (Goodfire report a 96% "perfect reader" ceiling for 10 levels) |
| **Detection** (Paulo et al. 2024, EleutherAI/delphi) | Given a whole example, does the judge say the neuron fires anywhere? Score = balanced accuracy. | 1 call per batch of ~5 examples | Balanced accuracy / AUC fail the extra-labels test; result depends heavily on what the negatives are |
| **Fuzzing** (Paulo et al. 2024) | Given the firing tokens highlighted, are they the ones the explanation names? | Same as detection | Rewards token-level precision only on the shown examples |
| **Embedding** (Paulo et al. 2024) | Is the explanation embedding closer to activating than to non-activating texts? AUROC. | ~free (one embedding model) | Weak; measures topic similarity, not firing |
| **Intervention / output-centric** (Paulo et al. 2024; Gur-Arieh et al. 2025) | If we steer the feature, does the generated text match the explanation (vs. steering random features)? | Several generations + judge | Needs subject model + steering strength calibration (they fix KL to 0.25/0.5) |
| **Generated-input / contrastive** (Huang et al. 2023 "Rigorously assessing NL explanations of neurons"; Gur-Arieh input-based eval; FADE (Puri et al. 2025)) | Write new text that should / should not fire the neuron per the explanation, run the model, compare. | 1 generation call + 2k forward passes | Generator writes stereotyped text; measures sufficiency more than necessity |
| **Judge rating** (Neuronpedia `jev_score`, `recall_alt`) | Does an LLM think the explanation fits the top examples? | 1 call | Not grounded in held-out data; favors fluent, broad explanations |

## Key sources

### Bills et al. 2023 – *Language models can explain neurons in language models* (OpenAI)
- Explainer writes explanation from top examples; simulator predicts 0–10 per token; score = correlation of
  simulated vs. true activations over top + random examples. "All at once" simulation reads the logprobs of
  digit tokens at every position in one forward pass (cheap with a local model).
- Also proposed ablation scoring (replace with simulated activations, measure output change) but used correlation
  for scale. Code: `openai/automated-interpretability` (fork: `hijohnnylin/automated-interpretability`,
  now `decoderesearch/automated-interpretability`).

### Paulo et al. 2024 – *Automatically interpreting millions of features in LLMs* (EleutherAI, delphi)
- Detection, fuzzing, embedding, surprisal and intervention scoring. Fast, cheap, scales to millions.
- This is what Neuronpedia's `apps/autointerp` server wraps (`eleuther_fuzz`, `eleuther_recall`, `eleuther_embedding`).

### Oikarinen, Yan, Weng 2025 – *Evaluating Neuron Explanations: A Unified Framework with Sanity Checks* (arXiv 2506.05774)
- Unifies 18 metrics. Two sanity tests: **Missing Labels** (explanation too specific: randomly drop half the
  positives) and **Extra Labels** (too generic: double the positives). A good metric must decrease in both.
- **Pass both**: F1, IoU, Pearson correlation (over all data), cosine, AUPRC.
- **Fail extra-labels** (i.e. reward over-broad explanations): Recall, *Balanced accuracy*, *AUC*,
  Correlation with top-and-random sampling, Accuracy, Spearman.
- Meta-eval (AUPRC at picking the correct explanation): Correlation 0.88, Cosine 0.87, AUPRC 0.84, F1 0.81,
  Recall 0.67, Spearman 0.09.
- → Directly relevant: Neuronpedia's detection/fuzz scores are balanced accuracy over 20 top examples + ≤5
  zero examples + 2 fixed decoys, so they are in the "fails extra-labels" regime. Code: `Trustworthy-ML-Lab/Neuron_Eval`.

### Gur-Arieh et al. 2025 – *Enhancing automated interpretability with output-centric feature descriptions* (ACL 2025)
- Input-based eval: LLM writes k activating + k neutral texts from the description; faithful if mean max-activation
  of activating > neutral.
- Output-based eval: steer the feature and two random features at matched KL (0.25 / 0.5), generate, judge picks
  which of 3 sets matches the description (chance 1/3).
- MaxAct descriptions win input-side, VocabProj/TokenChange win output-side, ensembles best on both.
  For Llama-3.1-8B MLP neurons: MaxAct 85.6 input / 36.9 output. Code: `yoavgur/Feature-Descriptions`.
- → Neuronpedia already stores both kinds of labels (`aspect` = ACTIVATION vs STEERING) and must score them differently.

### Goodfire 2026 – *Neurons as an Interpretable Basis* (Qwen3.6-35B-A3B)
- **Unit = neuron pole**, positive and negative scored separately ("negative activations are as causally relevant").
- Held-out passages from three bands: p99.9–99.99, p99.99+, top-1000. 58-token spans with the firing at token 45.
- **Simulation**: a non-autoregressive decision model (Jev) gives a probability for each level 0–9 per token; a
  per-neuron lookup table maps level → mean measured activation. Simulated values replace real ones on the span.
- **Metric**: KL recovery = 1 − mean(KL(sim‖clean)) / mean(KL(zero‖clean)); ceiling (perfect 10-level reader) 96%.
  Reported 73% of ceiling pooled (56% / 64% / 76% by band).
- **Detection**: judge picks which of two snippets fires; distractor stays below the pole's own p90 on every token.
  0.91 all distractors, 0.885 same-expert distractors, 0.946 random text.
- Text alone explains only ~14% of variance in firing *size* (gate inputs 59%) → strength is hard to predict from text.
- → The current best reference standard; expensive but the KL part is cheap once you can run the model.

### Anthropic 2026 – *Returning to the neuron basis, part 2: applications*
- Does not score explanations; uses Transluce descriptions + top-10 J-lens tokens as neuron labels, and evaluates
  neurons as detectors (AxBench AUROC 0.903 with description-retrieved neurons) and steerers (Claude judge).
- → An "explanation retrieval" use case: a label is good if searching labels finds the right neuron for a concept.
  This suggests a retrieval/identification metric (pick the right neuron among distractors).

### Choi et al. 2024 (Transluce) – *Scaling automatic neuron description*
- Fine-tuned Llama-3.1-8B explainer + simulator; simulation scores comparable to frontier models at a fraction of
  the cost. → Evidence that a small open-weights simulator is viable for Neuronpedia-scale scoring.

### Also relevant
- Huang et al. 2023, *Rigorously assessing natural language explanations of neurons*: precision/recall with
  LLM-generated test inputs; finds explanations from Bills et al. have low precision.
- Heap et al. 2025, *SAEs can interpret randomly initialized transformers*: autointerp scores barely distinguish
  trained from random models → scores need controls / baselines.
- FADE (Puri et al. 2025): clarity / responsiveness / purity / faithfulness; synthetic concept data.
- DECODE (arXiv 2611.17856): different faithfulness metrics disagree on the same explanation; use metric ensembles.
- AxBench (Wu et al. 2025): concept detection + steering benchmark.

### 2026: what do the scores actually measure? (read 2026-12-17)
- **Chen 2026**, *Scoring Explanations Without Reading Them* (arXiv 2610.37676): explanation-free rules match LLM
  scorers on stored Neuronpedia fuzzing runs (GPT-2 small L8: a mark-count rule 0.969 vs. stored LLM scorers 0.838
  balanced accuracy; a centre-token rule 0.979). 91.3% of stored activating examples peak on token 9; the centre
  prior alone reaches pooled r = 0.732. Recommendation: report every score beside the best explanation-free rule;
  random-offset windows; matched marks. → Our peak-centred crops have the same shortcut (RESULTS §17).
- **van der Ben et al. 2026**, *Building Fast, Evaluating Slow* (arXiv 2607.19386): methodological variance exceeds
  architectural variance; the example draw alone is 59% of simulation-score variance on Pythia-160M; detection is
  the most stable metric. Recommendation: vary draws, report ICC and top-k Jaccard. → our split-half test (§17).
- **Govind et al. 2026**, *Autointerp Simulation Scores Track Token Naming, Not Explanation Truth* (NeurIPS 2026):
  2×2 of naming the trigger token × true/false gloss on 16 GemmaScope latents: naming adds +0.305, a false gloss
  costs 0.021 once the token is named. → our false-gloss test (§18).
- **leogao 2026**, *Neural networks are not already clean* (LessWrong): "if you can't simulate the neuron in a way
  that doesn't degrade the model, you don't really understand the neuron"; correlation scoring is "kinda terrible";
  prefer downstream KL on a large dataset; weak activations matter. Thread: Paulo reports RL on a KL reward for the
  explainer "largely unsuccessful" at 14B.
- **Anthropic 2026, part 1** (*Returning to the neuron basis: answering three objections*): blind readout test with
  control readouts (73% / 31% / 19% related at high / middle / low J-share vs 4–6% for controls); output vectors read
  with the J-lens because logit-lens reads "are often incoherent before the last layers"; one main concept per sign
  for most neurons. → steering-token evidence (§19).

## How the label sources on Neuronpedia validate their own labels

(From the projects' READMEs / sites, read 2026-12-16; numbers as reported.)

- **Model Mapper** (James Phoenix; `jphoenix-dev/ModelMapper`, LABELLING.md). Labels written from half of a
  vocabulary sweep (12 template sentences). *Label exam*: a blind judge sees only the description and must pick
  held-out favourite tokens among surface-matched decoys; pass = AUC ≥ 0.75 **and** AUC − control ≥ 0.20, where
  the control is the same test with five other neurons' descriptions. Also a generative check, a real-text exam
  with same-token decoys, graded simulation (median rank correlation: gate 0.65, sides 0.55; other neurons'
  labels ≈ 0.1) and a **falsifier**: random pseudo-neurons through the same pipeline (≈ 1–4% pass).
  → Closest existing thing to what we propose: an absolute score *and* a null built from other labels.
- **neuron-lens** (a9lim, treetown). Labels by Claude Haiku 5.5 from a card of lens reads + top contexts.
  The displayed confidence has no published formula. README reports detection AUROC 0.75 (lens-only) / 0.87
  (contexts), blind-catalog AUROC 0.76–0.89 per pole vs. 0.47–0.53 with another pole's label, and token-level
  correlation **0.16** — i.e. simulation-style correlations for neurons are low in absolute terms, as we find.
- **Neuron Persona Library**, **Persona Neurons**: steering + "Who are you?" replies judged by Claude Haiku 5.5;
  weirdness/coherence and reproducibility (92% of clear personas reproduce across batch layouts), not accuracy.
  → These are STEERING labels; activation scorers do not apply.
- **Paulo & Belrose 2025** (arXiv 2507.08473, *Evaluating SAE interpretability without explanations*): intruder
  detection: an LLM sees 4 activating examples from one activation decile + 1 non-activating intruder and picks
  the intruder; accuracy averaged over deciles. Human vs. Claude Sonnet 3.5 Spearman 0.85 (humans 65% accuracy,
  inter-human 0.87); embedding clustering correlates weakly with humans (0.48); an 8B judge tracks humans poorly.
  It scores the *neuron's* interpretability, not a label → useful as a gate before ranking labels (an
  uninterpretable pole should show "no label is reliable" rather than a sorted list), alongside our dead flag and
  permutation p.
- Leads not yet read: Shabalin & Piotrowski 2026
  (arXiv 2610.24521, transcoder features ≈ neurons), Lu et al. 2026 (arXiv 2601.10387, persona judge).

## How our measurements line up with the literature

- **Oikarinen et al. 2025 (Extra-label test)**: confirmed on real Neuronpedia labels. Recall-style protocols
  (Neuronpedia's current top-20 + near-zero + decoys; a listwise LLM judge) rank an over-broad rewrite as high
  as the label (0.53 and 0.68), while correlation / AUPRC on a stratified set penalize it (0.79–0.89).
- **Bills et al. 2023 (token-list baselines are strong)**: confirmed: on held-out per-token prediction, a bare
  list of the explainer examples' peak tokens scores as well as the source labels. Example-level scoring (closer
  to Goodfire's / Jev's detection framing) separates them (own label wins 0.84).
- **Goodfire 2026 (KL recovery)**: the measure ranks labels sensibly on average, but with a 4B reader it is
  dominated by the reader and the neuron (own vs. unrelated per item: 60%). It is a frontier-reader reference.
- **Model Mapper / neuron-lens (score against a control of other labels)**: the per-neuron null is what makes
  token-level scores comparable across neurons (pooled separability 0.72 → 0.87); example-level ratings need it
  less (0.91 raw).
