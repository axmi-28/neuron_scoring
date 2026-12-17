#!/bin/bash
# Example-level scaling point: Qwen3-8B (8-bit; also the subject model) as simulator.
cd "$(dirname "$0")/.."
.venv/bin/python scripts/run_matching.py --sim qwen3-8b-8bit --n-items 40 --k 4 --mode exl > results/matching_qwen3-8b-8bit_exl.log 2>&1
echo "$(date +%H:%M) done matching 8b exl" >> results/queue_main.log
.venv/bin/python scripts/run_sanity.py --sim qwen3-8b-8bit --mode exl > results/sanity_qwen3-8b-8bit_exl.log 2>&1
echo "$(date +%H:%M) done sanity 8b exl" >> results/queue_main.log
