#!/bin/bash
cd "$(dirname "$0")/.."
while pgrep -f "scripts/queue2.sh" >/dev/null || pgrep -f "scripts/queue.sh" >/dev/null; do sleep 10; done
P=.venv/bin/python
$P scripts/run_kl.py --sim qwen3-4b-it --n-items 15 > results/kl_qwen3-4b-it.log 2>&1
echo QUEUE3_DONE
