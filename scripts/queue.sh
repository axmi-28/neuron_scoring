#!/bin/bash
# Sequential GPU queue (one MLX model process at a time on a 24 GB laptop).
cd "$(dirname "$0")/.."
while kill -0 69748 2>/dev/null; do sleep 5; done
P=.venv/bin/python
$P scripts/run_sanity.py --sim qwen3-1.7b > results/sanity_qwen3-1.7b.log 2>&1
$P scripts/run_kl.py --sim qwen3-1.7b --n-items 15 > results/kl_qwen3-1.7b.log 2>&1
$P scripts/run_matching.py --sim qwen3-4b-it --n-items 40 --k 4 > results/matching_qwen3-4b-it.log 2>&1
$P scripts/run_sanity.py --sim qwen3-4b-it > results/sanity_qwen3-4b-it.log 2>&1
$P scripts/run_matching.py --sim qwen3-1.7b --n-items 40 --k 4 --placeholder zero --no-legacy > results/matching_qwen3-1.7b_ph-zero.log 2>&1
$P scripts/run_matching.py --sim qwen3-1.7b --n-items 40 --k 4 --placeholder self --no-legacy > results/matching_qwen3-1.7b_ph-self.log 2>&1
$P scripts/rank_demo.py --sim qwen3-4b-it --judge qwen3-4b-it --null 8 > results/rank_demo.log 2>&1
echo QUEUE_DONE
