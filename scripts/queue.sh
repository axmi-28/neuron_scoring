#!/bin/bash
# Sequential GPU queue, phase 3: 4B simulator matching in two formats (decides the format downstream).
cd "$(dirname "$0")/.."
while kill -0 82307 2>/dev/null; do sleep 5; done
P=.venv/bin/python
$P scripts/run_matching.py --sim qwen3-4b-it --n-items 40 --k 4 > results/matching_qwen3-4b-it.log 2>&1
$P scripts/run_matching.py --sim qwen3-4b-it --n-items 40 --k 4 --placeholder zero --no-legacy > results/matching_qwen3-4b-it_ph-zero.log 2>&1
$P scripts/build_aug.py qwen3-4b-it > results/build_aug.log 2>&1
echo QUEUE_DONE
