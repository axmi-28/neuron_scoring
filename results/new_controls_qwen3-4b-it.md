# New controls (qwen3-4b-it)

## False gloss: right words, wrong meaning (38 labels)

Fraction of labels where the own label scores above its false gloss (chance 0.5), and the median gap.

| metric | own > false gloss | median own − false |
|---|---|---|
| `sim_corr` | 0.55 (n=38) | +0.011 |
| `token_auprc` | 0.58 (n=38) | +0.003 |
| `detection` | 0.61 (n=38) | +0.030 |
| `localization` | 0.41 (n=38) | -0.041 |
| `loc_corr` | 0.53 (n=38) | +0.003 |
| `exl_auprc` | 0.76 (n=38) | +0.151 |
| `exl_corr` | 0.84 (n=38) | +0.230 |

## Random-offset windows (24 items, own + 2 labels of other neurons)

Each example re-cropped to 33 tokens with the sampled peak at a random position. Centred = the original crops (peak 24 tokens in).

| metric | own > other, centred | own > other, random offset | own label median, centred → offset | explanation-free rule, centred → offset |
|---|---|---|---|---|
| `sim_corr` | 0.90 | 0.90 (n=48) | 0.09 → 0.08 | see §2 → 0.15 (window centre) |
| `token_auprc` | 0.94 | 0.83 (n=48) | 0.09 → 0.07 | see §2 → 0.07 (window centre) |
| `detection` | 0.85 | 0.85 (n=48) | 0.52 → 0.54 | see §2 → 0.35 (window centre) |
| `localization` | 0.78 | 0.77 (n=48) | 0.26 → 0.20 | see §2 → 0.50 (window centre) |

## Steering-token evidence (80 labels; judge qwen3-4b-it)

Own label vs. 4 labels of other neurons (same aspect) on the same token list; win rate (chance 0.5), top-1 (chance 0.2), and own > same label on the opposite pole's tokens.

| labels | evidence | own > other | top-1 | own > wrong pole |
|---|---|---|---|---|
| steering (51) | logit-lens tokens (today's pos_str / neg_str) | 0.80 | 0.63 | 0.83 (n=46) |
| steering (51) | tokens the steered model writes | 0.81 | 0.61 | 0.78 (n=46) |
| steering (51) | both lists | 0.81 | 0.63 | 0.78 (n=46) |
| activation (29) | logit-lens tokens (today's pos_str / neg_str) | 0.81 | 0.72 | 0.84 (n=28) |
| activation (29) | tokens the steered model writes | 0.79 | 0.62 | 0.86 (n=28) |
| activation (29) | both lists | 0.84 | 0.69 | 0.89 (n=28) |
