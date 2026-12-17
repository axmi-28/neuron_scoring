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
