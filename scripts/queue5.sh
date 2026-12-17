#!/bin/bash
# Phase 5: listwise judge (after queue4).
cd "$(dirname "$0")/.."
while pgrep -f "scripts/queue4.sh" >/dev/null; do sleep 10; done
P=.venv/bin/python
$P scripts/run_listwise.py --sim qwen3-4b-it > results/listwise_qwen3-4b-it.log 2>&1
echo QUEUE5_DONE
