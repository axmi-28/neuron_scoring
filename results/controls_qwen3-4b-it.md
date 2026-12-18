# Controls and stability (qwen3-4b-it, cached simulations)

40 matching items (own + up to 4 labels of other neurons); 0 cache misses skipped.

## 1. What a token-level score is made of

Own label vs. other neurons' labels, same token-level simulations, each component scored on its own.

| component | what it asks | own > other (matching) | own label's median value |
|---|---|---|---|
| `sim_corr` | blend (token Pearson) | 0.92 (n=160) | 0.10 |
| `token_auprc` | blend (token AUPRC) | 0.89 (n=160) | 0.10 |
| `detection` | which texts fire (max over tokens, AUPRC) | 0.85 (n=160) | 0.51 |
| `localization` | in a firing text, is the top-predicted token a firing one | 0.73 (n=160) | 0.29 |
| `loc_corr` | within-text Pearson, firing texts | 0.85 (n=160) | 0.18 |
| `magnitude` | how strongly, among firing texts (Pearson) | 0.51 (n=160) | 0.01 |

## 2. Explanation-free rule: predict the crop position of the sampled peak

Same windows, same thresholds. Detection is constant for this rule (every window gets one 1), so its AUPRC equals the firing base rate.

| metric | position rule (median) | own label (median) | own label beats the rule |
|---|---|---|---|
| `sim_corr` | 0.34 | 0.10 | 0.03 (n=40) |
| `token_auprc` | 0.11 | 0.10 | 0.55 (n=40) |
| `detection` | 0.34 | 0.51 | 0.93 (n=40) |
| `localization` | 0.89 | 0.29 | 0.03 (n=40) |

## 3. Split-half stability of the within-neuron ranking

30 random half/half splits of each neuron-pole's held-out examples (stratified by source). For each split, the 5 candidate labels are ranked on each half. Reported: mean Spearman between the two halves' rankings, how often both halves put the same label first, and how often the own label is first on a half.

| scorer | Spearman between halves | same label first on both halves | own label first (per half) |
|---|---|---|---|
| token `sim_corr` | 0.57 | 0.66 | 0.75 |
| token `token_auprc` | 0.43 | 0.62 | 0.71 |
| token detection only | 0.24 | 0.42 | 0.58 |
| example-level `exl_auprc` | 0.51 | 0.78 | 0.82 |
| example-level `exl_corr` | 0.46 | 0.77 | 0.81 |
| legacy selection, AUROC | 0.25 | 0.43 | 0.52 |

## 4. Recall and false alarms on the sanity variants (example-level ratings)

A label 'predicts firing' on a held-out text when its expected rating is ≥ 4.5. Firing = peak ≥ 0.3 × the median top peak of the pole.

| label | n | recall (firing texts rated ≥ 4.5) | false alarms (quiet texts rated ≥ 4.5) | false alarms on opposite-pole texts | mean rating, firing | mean rating, quiet |
|---|---|---|---|---|---|---|
| own | 38 | 0.46 | 0.10 | 0.17 | 4.1 | 1.2 |
| broader | 38 | 0.36 | 0.12 | 0.22 | 3.5 | 1.6 |
| narrower | 38 | 0.22 | 0.03 | 0.05 | 2.2 | 0.5 |
| paraphrase | 38 | 0.38 | 0.09 | 0.17 | 3.6 | 1.3 |
| wrong_pole | 38 | 0.16 | 0.19 | 0.56 | 1.7 | 1.9 |

Paired: broader has more false alarms than own on 0.55 of labels (ties 0.21); narrower has lower recall than own on 0.71 (ties 0.24).
