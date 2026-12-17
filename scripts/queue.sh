#!/bin/bash
# Sequential GPU queue, phase 2: simulator format ablation first (it decides the format for later runs).
cd "$(dirname "$0")/.."
while kill -0 79492 2>/dev/null; do sleep 5; done
P=.venv/bin/python
$P scripts/run_matching.py --sim qwen3-1.7b --n-items 40 --k 4 --placeholder zero --no-legacy > results/matching_qwen3-1.7b_ph-zero.log 2>&1
$P scripts/run_matching.py --sim qwen3-1.7b --n-items 40 --k 4 --placeholder self --no-legacy > results/matching_qwen3-1.7b_ph-self.log 2>&1
$P scripts/build_aug.py qwen3-4b-it > results/build_aug.log 2>&1
$P scripts/run_contrastive.py --gen qwen3-4b-it --n-items 20 > results/contrastive.log 2>&1
echo QUEUE_DONE
