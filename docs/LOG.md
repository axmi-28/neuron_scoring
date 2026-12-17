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
