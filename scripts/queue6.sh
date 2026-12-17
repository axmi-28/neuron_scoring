#!/bin/bash
# Phase 6 (after queue5): 4B sanity (v1, aug), KL reference, contrastive, score-guided selection, rank demo.
cd "$(dirname "$0")/.."
while pgrep -f "scripts/queue5.sh" >/dev/null; do sleep 10; done
P=.venv/bin/python
$P scripts/run_sanity.py --sim qwen3-4b-it > results/sanity_qwen3-4b-it.log 2>&1
$P scripts/run_kl.py --sim qwen3-4b-it --n-items 15 > results/kl_qwen3-4b-it.log 2>&1
$P scripts/run_sanity.py --sim qwen3-4b-it --set aug > results/sanity_qwen3-4b-it_aug.log 2>&1
$P scripts/run_select.py --sim qwen3-4b-it --gen qwen3-4b-it --n-items 12 > results/select_qwen3-4b-it.log 2>&1
$P scripts/run_contrastive.py --gen qwen3-4b-it --n-items 12 > results/contrastive_qwen3-4b-it.log 2>&1
$P scripts/rank_demo.py --sim qwen3-4b-it --judge qwen3-4b-it > results/rank_demo.log 2>&1
echo QUEUE6_DONE
