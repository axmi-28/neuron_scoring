#!/bin/bash
# Master queue (replaces queue.sh..queue7.sh), ordered by value; one MLX process at a time.
cd "$(dirname "$0")/.."
while pgrep -f "run_sanity.py --sim qwen3-4b-it$" >/dev/null || pgrep -f "run_matching.py" >/dev/null; do sleep 10; done
P=.venv/bin/python
run() { echo "$(date +%H:%M) start $1" >> results/queue_main.log; shift_log=$1; shift; "$@" > "results/$shift_log.log" 2>&1; echo "$(date +%H:%M) done $shift_log" >> results/queue_main.log; }
# (done before restart: matching exl, sanity token-level)
run sanity_qwen3-4b-it_exl $P scripts/run_sanity.py --sim qwen3-4b-it --mode exl
run kl_qwen3-4b-it $P scripts/run_kl.py --sim qwen3-4b-it --n-items 15
run listwise_qwen3-4b-it $P scripts/run_listwise.py --sim qwen3-4b-it
run baselines_qwen3-4b-it $P scripts/run_baselines.py --sim qwen3-4b-it
run pipeline_demo $P scripts/demo_pipeline.py --sim qwen3-4b-it 9/10358 31/4954 24/2665 10/2848 12/7434 9/2857 18/7807 2/7503
run build_aug $P scripts/build_aug.py qwen3-4b-it
run sanity_qwen3-4b-it_aug_exl $P scripts/run_sanity.py --sim qwen3-4b-it --set aug --mode exl
run sanity_qwen3-4b-it_aug $P scripts/run_sanity.py --sim qwen3-4b-it --set aug
run select_qwen3-4b-it $P scripts/run_select.py --sim qwen3-4b-it --gen qwen3-4b-it --n-items 12
run contrastive_qwen3-4b-it $P scripts/run_contrastive.py --gen qwen3-4b-it --n-items 12
echo "$(date +%H:%M) QUEUE_MAIN_DONE" >> results/queue_main.log
