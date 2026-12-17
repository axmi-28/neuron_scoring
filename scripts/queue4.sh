#!/bin/bash
# Phase 4: runs after queue.sh. Example-level (cheap) matching, then score-guided selection check.
cd "$(dirname "$0")/.."
while pgrep -f "scripts/queue.sh" >/dev/null; do sleep 10; done
P=.venv/bin/python
$P scripts/run_matching.py --sim qwen3-4b-it --n-items 40 --k 4 --mode exl > results/matching_qwen3-4b-it_exl.log 2>&1
echo QUEUE4_DONE
