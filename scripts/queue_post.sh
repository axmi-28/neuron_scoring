#!/bin/bash
# After queue_main.sh: example-level pipeline demo.
cd "$(dirname "$0")/.."
while pgrep -f "scripts/queue_main.sh" >/dev/null; do sleep 15; done
.venv/bin/python scripts/run_listwise.py --sim qwen3-4b-it > results/listwise_qwen3-4b-it.log 2>&1
.venv/bin/python scripts/demo_pipeline.py --sim qwen3-4b-it --mode exl 9/10358 31/4954 24/2665 10/2848 12/7434 9/2857 18/7807 2/7503 > results/pipeline_demo_exl.log 2>&1
echo "$(date +%H:%M) QUEUE_POST_DONE" >> results/queue_main.log
