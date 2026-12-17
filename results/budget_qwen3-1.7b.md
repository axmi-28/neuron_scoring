
## Budget / composition (results/matching_qwen3-1.7b.jsonl, 40 items)

| scoring set | examples | ~prompt tokens | win (sim_corr) | win (token_auprc) |
|---|---|---|---|---|
| stratified | 8 | 1342 | 0.734 | 0.651 |
| stratified | 16 | 2685 | 0.735 | 0.683 |
| stratified | 24 | 4028 | 0.775 | 0.768 |
| stratified | 36 | 6042 | 0.805 | 0.782 |
| stratified | 53 | 8896 | 0.825 | 0.821 |
| top only (ranks 13-24) | – | – | 0.684 | 0.736 |
| bands only | – | – | 0.719 | 0.711 |
| top + bands (no anti) | – | – | 0.819 | 0.827 |
| full (top + bands + anti) | – | – | 0.825 | 0.821 |

Split-half reliability of sim_corr (Pearson across 200 label-neuron pairs): 0.479; Spearman-Brown full-length: 0.648
