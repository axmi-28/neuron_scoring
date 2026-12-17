#!/bin/bash
# Second sequential queue: starts when queue.sh finishes.
cd "$(dirname "$0")/.."
while pgrep -f "scripts/queue.sh" >/dev/null; do sleep 10; done
P=.venv/bin/python
$P scripts/build_aug.py qwen3-4b-it > results/build_aug.log 2>&1
$P scripts/run_sanity.py --sim qwen3-4b-it --set aug > results/sanity_qwen3-4b-it_aug.log 2>&1
$P scripts/run_contrastive.py --gen qwen3-4b-it --n-items 20 > results/contrastive.log 2>&1
$P scripts/run_matching.py --sim qwen3-8b-8bit --n-items 40 --k 4 --no-legacy > results/matching_qwen3-8b-8bit.log 2>&1
echo QUEUE2_DONE
