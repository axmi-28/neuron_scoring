#!/bin/bash
# After queue_after.sh: does a 1.7B simulator suffice for the example-level scorer? (cost floor)
cd "$(dirname "$0")/.."
while pgrep -f "scripts/queue_after.sh" >/dev/null; do sleep 15; done
.venv/bin/python scripts/run_matching.py --sim qwen3-1.7b --n-items 40 --k 4 --mode exl > results/matching_qwen3-1.7b_exl.log 2>&1
.venv/bin/python scripts/run_sanity.py --sim qwen3-1.7b --mode exl > results/sanity_qwen3-1.7b_exl.log 2>&1
echo "$(date +%H:%M) QUEUE_AFTER2_DONE" >> results/queue_main.log
