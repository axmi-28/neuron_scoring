#!/bin/bash
# After queue_final.sh: rerun the pipeline demo (fixed z floor + per-pole tiers; simulations are cached).
cd "$(dirname "$0")/.."
while pgrep -f "scripts/queue_final.sh" >/dev/null; do sleep 15; done
.venv/bin/python scripts/demo_pipeline.py --sim qwen3-4b-it --mode both 9/10358 31/4954 24/2665 10/2848 12/7434 9/2857 18/7807 2/7503 > results/pipeline_demo_both.log 2>&1
echo "$(date +%H:%M) QUEUE_AFTER_DONE" >> results/queue_main.log
