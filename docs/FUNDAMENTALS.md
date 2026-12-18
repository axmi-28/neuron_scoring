# What scoring a neuron explanation fundamentally needs (brainstorm, 2026-12-17)

Second pass, after re-reading the sources (Goodfire 2026; Anthropic neuron basis parts 1–2; leogao "Neural
networks are not already clean" and the "already clean" threads; Chen 2026 *Scoring Explanations Without
Reading Them*; van der Ben et al. 2026 *Pipeline Choices Dominate Autointerpretability Score Variance*;
Govind et al. 2026 *Simulation Scores Track Token Naming, Not Explanation Truth*; Oikarinen et al. 2025).

## 1. A label is a claim; a score is a test of that claim

A label for one neuron pole claims a map: *text → how strongly this pole fires*, or for a STEERING label,
*pushing this pole → what the model writes*. Scoring = asking an independent reader to use only the label to
predict held-out behavior, then grading the prediction. Five things have to be right for the number to mean
anything:

| ingredient | question | what goes wrong if it is skipped | what we do |
|---|---|---|---|
| **unit** | which claim is being tested? | a NEGATIVE-pole or STEERING label graded on positive inputs (43% / 57% of labels today) | route by pole × aspect |
| **evidence distribution** | which texts is the prediction graded on? | top-only → recall → broad labels win; in-sample → explainer's own examples | held-out top 13–24 + every quantile band + opposite-pole examples |
| **reader** | who turns the label into predictions? | a reader that can win without reading the label (position cues, token naming) | LLM simulator with fixed prompt; check against explanation-free rules |
| **loss** | how is the prediction graded? | balanced accuracy / AUROC pass over-broad labels | AUPRC / correlation (pass both Oikarinen sanity tests) |
| **reference** | compared to what? | raw numbers not comparable across neurons; noise read as signal | null of other neurons' labels (z), paired bootstrap ties, explanation-free floors |

## 2. What a score mixes, and how to pull it apart

A token-level simulation score is a blend of three different abilities:

1. **Detection (between texts)**: which texts contain a firing at all. This is what a topic label is about.
2. **Localization (within a text)**: given the text fires, which token. This is what a token list is about.
   Govind et al.: naming the trigger token adds +0.31 to the simulation score; a false gloss on a named token
   changes it by only 0.02. Our earlier finding agrees: a bare list of peak tokens matches the source labels
   on token-level scores (floor 0.47–0.50), but loses at example level (0.84).
3. **Magnitude**: how strongly. Goodfire: text explains ~14% of firing size; mostly out of a label's reach.

A single number hides which one a label is good at. The product question ("which label should a reader trust
for this neuron?") is mostly about (1) for topic labels and (2) for token labels, so we report the components
separately and let the headline be the detection part (example-level), with localization as a second column.

## 3. Shortcuts a reader can take (and the controls that catch them)

- **Position**: our crops put the peak 24 tokens in (Chen 2026: 91% of stored examples peak on token 9; a
  centre-token rule reaches 0.98 balanced accuracy). Control: a position-only rule on the same windows, and
  random-offset windows.
- **Token naming**: control: a token list of the explainer examples' peak tokens (have it), and false-gloss
  labels (right tokens, wrong meaning).
- **Prior rating level**: a reader that rates everything 6 still gets AUROC 0.5; ranking-free metrics are
  fine, thresholded ones are not.
- **Label length / fluency**: broad, fluent labels look plausible to a judge (listwise judge: own > broader
  only 0.68). Control: the broader/narrower variants.
- **Empty label**: a reader may score well with no label at all if the evidence is easy (Chen: a trained
  scorer keeps 83% of its score blank). Control: blank label on the same items.

## 4. Stability is part of validity

van der Ben et al.: the example draw alone is 59% of simulation-score variance; top-k feature rankings are not
stable across corpora. For us the question is narrower: is the *ranking of a neuron's labels* stable when the
held-out examples are resampled? Measure split-half agreement of the within-neuron ranking (own vs. 4 others),
per scorer.

## 5. Precision and recall are what a reader wants to know

"Ranked low" is not actionable; "covers the strong firings but also predicts firing on unrelated wine texts"
is. With held-out bands and opposite-pole examples we can read off, per label:
- **recall** = share of firing examples the label rates as firing,
- **false-alarm rate** = share of non-firing examples (low bands, opposite pole) it rates as firing.
Broad labels should show high recall and high false alarms; narrow labels low recall and low false alarms.
If that holds on the broader/narrower variants, the pair is a diagnostic worth showing next to the rank.

## 6. Output side: what a STEERING label should be graded on

Neuronpedia's promoted tokens are a logit-lens read of the neuron's output vector. Anthropic (part 1) note
that logit-lens reads are often incoherent before the last layers and use the J-lens instead; Gur-Arieh et al.
use the change in next-token distribution when the feature is steered ("TokenChange"). Grading a STEERING
label on the tokens the model actually writes more of when the pole is pushed is closer to the claim than
grading it on the unembedding of the output vector. Cheap to compute with the subject model (forward passes,
no generation).

## 7. What number should go up (the short answer we act on)

- Headline for ACTIVATION labels: example-level held-out detection AUPRC on the pole, as a z against labels
  written for other neurons, reported with ties.
- Second column: localization (does it find the token), as its own number.
- Diagnostics: recall / false alarms, and "beats the explanation-free floor" as a gate.
- Reference (offline): KL recovery with a strong reader (leogao, Goodfire): it weights firings by how much they
  matter downstream, and weak firings matter too.
- STEERING labels: fit to the tokens the steered model writes more of, against other neurons' labels.
