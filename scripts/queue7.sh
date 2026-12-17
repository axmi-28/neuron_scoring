#!/bin/bash
# Phase 7 (after queue6): end-to-end pipeline demo on multi-label neurons (+ one dead neuron).
cd "$(dirname "$0")/.."
while pgrep -f "scripts/queue6.sh" >/dev/null; do sleep 10; done
.venv/bin/python scripts/demo_pipeline.py --sim qwen3-4b-it 9/10358 31/4954 24/2665 10/2848 12/7434 9/2857 18/7807 2/7503 > results/pipeline_demo.log 2>&1
echo QUEUE7_DONE
