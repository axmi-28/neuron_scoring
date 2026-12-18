# Work log

Running log of the autonomous session (times MST).

- **2026-12-16 20:45** Start. Read the research-notes doc (neuron-basis section), Neuronpedia's
  `apps/autointerp` (wraps old `sae_auto_interp` fuzz/detection/embedding) and the webapp scorers
  (`recall_alt`, `eleuther_*`, `jev_*`). No GPU key / LLM API key available in this environment, so
  experiments run locally on Apple M5 with MLX (open-weights simulator + subject model).
- **20:50** Found public neuron dashboards (`dashboards.neuronpedia.org/v2/<model>`) with top/bottom
  examples, quantile bands and stats; explanations via `/api/feature/<model>/<layer>/<index>` carry
  `pole` and `aspect` fields. Wrote `nscore/data.py`.
- **21:00** Literature pass (docs/LITERATURE.md): Goodfire KL-recovery simulation, Oikarinen et al.
  sanity checks, Gur-Arieh output-centric eval.
- **21:10** Audit numbers on 110 random Qwen3-8B neurons: 43% of explanations NEGATIVE-pole, 57% STEERING,
  55% of neurons have no near-zero examples (legacy negatives = 5 fixed decoys only). Wrote DESIGN.md.
- **21:25** Logprob simulator (`nscore/scorers/simulation.py`, all-at-once, digits 0-9, LM head only at slots).
  Qwen3-1.7B: 9k-token scoring set in ~2.3 s. First check on 9/10358: correct label wins on each pole.
  Digit mass is low (~1%) because the model copies the `unknown` placeholder → format ablation TODO.
- **21:40** Subject model hook (`nscore/subject.py`, MLX 8-bit Qwen3-8B): reproduces dashboard activations
  (median window corr 0.975–1.000, peaks within ~10%). KL-recovery scorer written (`substitution.py`).
  Webapp patch for pole/aspect: `integration/webapp-pole-aspect.patch`.
- **21:30** Matching (1.7B sim, 32/40 items): proposed sim_corr win 0.82 / token_auprc 0.83 vs legacy AUROC 0.78;
  top-only correlation 0.67. logit_fit for STEERING labels: win 0.78 (4B judge, ~1 s/label).
- **21:35** Machine was swapping (25 GB) with 4 MLX processes → capped Metal cache, moved to a sequential
  queue (`scripts/queue.sh`). Contrastive scorer v2 (minimal pairs) after v1's 4B near-misses kept the concept.
  INTEGRATION.md + reference FastAPI route (`integration/autointerp_route.py`), unit tests.
- **21:45** 1.7B matching final (40 items): sim_corr win 0.825 / top-1 0.70; token_auprc 0.825 / 0.75;
  legacy AUROC 0.775 / 0.55. Budget curve: 8 ex → 0.73, 53 ex → 0.825; top+bands is what matters.
  Split-half reliability 0.65 (1.7B). Permutation falsifier p<.05: own 28% vs unrelated 11%.
- **21:55** Sanity (1.7B, 38 labels): own > broader: sim_corr 0.79 vs legacy AUROC 0.63 (legacy rewards
  over-broad labels, as Oikarinen et al. predict); own > narrower 0.66 / token_auprc 0.76 vs legacy 0.71;
  wrong pole token_auprc 0.82.
- **21:58** New: label-independent augmentation (`nscore/augment.py`): generator writes related +
  sibling-topic variants of the top examples, subject model labels them. Wine neuron: beer/kombucha/café
  texts ≈ 0.3–4.8 vs wine texts 9–24 → real hard negatives for too-broad labels. Queued sanity on aug set.
- **21:55** Found the simulator format problem: with the `unknown` placeholder only ~1% (1.7B) / ~5% (4B)
  of probability is on digits; renormalized levels drift by chunk (1.7B predicts ~3/9 on unrelated text).
  Alternatives: `zero` (rows teacher-forced to 0, mass 1.0) and `self` (two-pass). 4B mini-test: zero gives
  the sharpest separation (pandas neuron: precise label 0.40 vs unrelated −0.01). 1.7B matching with zero:
  token_auprc 0.85 (↑) but sim_corr 0.72 (↓). Killed the 1.7B KL run (format-limited); will redo with 4B.
- **22:00** Null calibration (`nscore/calibrate.py`): pooled own-vs-unrelated AUROC with one global threshold:
  raw 0.65 → per-neuron z vs 3 leave-one-out null labels 0.78–0.80. Raw scores are not comparable across
  neurons; a tiny per-neuron null fixes most of it.
- **22:10** Cheap example-level simulation (`simulate_examples`): one digit per example, instruction prefix
  KV-cached once, ~2.3k tokens / 8 s for 53 examples (vs ~9k tokens token-level). Spot check 4B: pandas
  precise label corr 0.71 vs unrelated −0.07; wine 0.73 vs "food and drink" 0.21. Works with chat APIs that only
  return top-20 logprobs of a *generated* token (OpenAI/Gemini), unlike the token-level version.
- **22:12** Listwise judge (`nscore/scorers/listwise.py`): all labels of one neuron in one prompt, letter
  logprobs, cyclic-shift debiased. Wine neuron: correct label 0.98 vs "food and drink" 0.015.
- **22:15** Format ensembling (1.7B): z-mean of `unknown` sim_corr + `zero` token_auprc → matching win
  0.887 (top-1 0.775) vs 0.825/0.850 alone. Two prompt formats make partly independent errors.
- **22:40** 4B matching done (40 items): `sim_corr` win 0.919, top-1 0.85, NEG 0.97 vs legacy AUROC 0.81 / NEG 0.70.
  Reliability 0.74 (1.7B: 0.65). Falsifier: own p<.05 50% vs unrelated 18%. Calibration pooled AUROC 0.72 → 0.87.
  1.7B `self` format: sim_corr 0.850 / top-1 0.78 (best single 1.7B config, 2× cost).
- **22:50** Dead neurons (gate never opens: 4/110, 2 labeled) explain 2 of the 6 4B matching failures →
  `neuron_status`. Paired bootstrap tie detection: ≥0.9 confidence orders 76% of pairs, 97.5% correctly (4B).
  `nscore/pipeline.py::rank_neuron` = routing + pole + null z + tie tiers + dead flag (the product call).
- **23:10** 4B `zero` format: sim_corr 0.856 vs `unknown` 0.919; no ensemble gain. Format question closed: `unknown`
  for ≥4B. Master queue (`scripts/queue_main.sh`) now running exl → sanity → KL → listwise → baselines → demo → aug → select → contrastive.
- **23:18** Example-level (`exl`) 4B matching: exl_corr win 0.931, **exl_auroc win 0.963 / top-1 0.93**, NEG 1.00,
  in 8 min for 200 sims (token-level: 30 min). Raw pooled separability 0.93–0.94 *without* calibration (token-level
  0.72 raw / 0.87 z): independent per-text ratings don't drift, so the absolute scale means the same on every
  neuron; null z slightly *hurts* it (0.88–0.90, noisy 3-label null std). Pending: does it pass the
  broader/narrower sanity tests? (it can't see *which token* fires).
- **23:45** 4B sanity (token): token_auprc broad 0.89 / narrow 0.76 / wrong pole 0.92; legacy AUROC 0.53 / 0.62.
  exl sanity: exl_auprc 0.79 / 0.74 / 0.89 — cheaper, better matching and absolute calibration, softer on
  over-broad labels. z-mean token_auprc + exl_auprc 0.84 / 0.82 / 0.97.
- **00:05** KL reference (4B reader, 15 items): mean lift own 0.13 ≈ paraphrase > narrower 0.08 > broader ≈ unrelated 0.04,
  but per item own > unrelated only 60%; own/paraphrase lift r = 0.91 across neurons → KL measures the reader at
  this scale. Negative result: not a usable reference without a strong reader. Listwise crashed on a dead neuron
  (NaN typical) → fixed, re-queued.
- **00:15** Floors/gaming (38 labels): token-level scores can't tell real labels from a bare token list (own wins
  0.47–0.50) but punish stuffing (0.68–0.74); example-level is the reverse (0.82–0.84 vs list, 0.61–0.71 vs stuffing).
  Complementary biases → z-mean ensemble.
- **00:16** Listwise judge (4B, 38 neurons): matching win 0.93 / top-1 0.84 at ~0.5 s per label, but own > broader
  only 0.68 (own > narrower 0.97) → breadth-biased like the legacy detection scorers. Not the score of record.
- **00:55** Selection/Goodhart (12 neurons): best-of-4 generated by cheap score → contrastive AUROC 0.717 vs median 0.694;
  source labels 0.837. Weak positive, no collapse. Aug sanity (exl): mixed, within noise.
- **01:15** Token-level sanity with augmentation: sim_corr 0.82 / 0.82 / 0.87 (from 0.79 / 0.74 / 0.84); token_auprc unchanged.
- **01:30** Contrastive (12 labels): own > unrelated AUROC 0.90, > broader 0.82, but > narrower 0.36 (sufficiency bias).
  Pipeline demo regenerated with the z floor and per-pole tiers. 1.7B exl running.
- **01:36** 1.7B example-level: matching exl_corr 0.925 (top-1 0.82; 1.7B token-level 0.825, 4B token-level 0.919),
  raw separability 0.89, sanity 0.82 / 0.61 / 0.89. The simple per-text question is robust to small simulators.
  All queued runs done.
- **02:10** 8B example-level: matching 0.938 / 0.950 / 0.956 (saturated), sanity broader 0.71–0.79 (same as 4B) →
  the exl broadness weakness is structural, not simulator size. Keeps token-level in the recommended combination.
- **02:17** 8B example-level floors: own > token list 0.76–0.79, > kitchen sink 0.68–0.79 (stuffing penalized more
  than at 4B). End of the run; all results committed.
- **02:26** Replication (seed 1, 28/40 new labels): exl_auprc matching 0.875 (vs 0.944), exl_auroc 0.922 (vs 0.963).
  Ordering replicates; absolute numbers ±0.07–0.08. Added RESULTS §16 and caveat in README.
- **02:46** Token-level on sample 2: sim_corr 0.869, token_auprc 0.787, z-mean with exl_auprc 0.894 → protocol ordering
  replicates on a second sample. Stopping here.
- 2026-12-17 (second pass): re-read sources (3 new 2026 papers on what autointerp scores measure); FUNDAMENTALS.md; controls (decomposition, position rule, split-half), false gloss, random offsets, steered tokens; label_diagnostics in pipeline; mockup updated; overview doc.
