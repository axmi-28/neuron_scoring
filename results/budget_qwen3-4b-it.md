
## Budget / composition (results/matching_qwen3-4b-it.jsonl, 40 items)

| scoring set | examples | ~prompt tokens | win (sim_corr) | win (token_auprc) |
|---|---|---|---|---|
| stratified | 8 | 1338 | 0.810 | 0.737 |
| stratified | 16 | 2677 | 0.828 | 0.827 |
| stratified | 24 | 4015 | 0.863 | 0.826 |
| stratified | 36 | 6023 | 0.900 | 0.864 |
| stratified | 53 | 8868 | 0.919 | 0.885 |
| top only (ranks 13-24) | – | – | 0.888 | 0.892 |
| bands only | – | – | 0.875 | 0.803 |
| top + bands (no anti) | – | – | 0.912 | 0.885 |
| full (top + bands + anti) | – | – | 0.919 | 0.885 |

Split-half reliability of sim_corr (Pearson across 200 label-neuron pairs): 0.582; Spearman-Brown full-length: 0.736
