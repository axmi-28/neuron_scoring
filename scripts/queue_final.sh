#!/bin/bash
# Final queue (replaces queue_main.sh / queue_post.sh after baselines), cheapest first.
cd "$(dirname "$0")/.."
while pgrep -f "run_baselines.py" >/dev/null; do sleep 10; done
P=.venv/bin/python
run() { echo "$(date +%H:%M) start $1" >> results/queue_main.log; local name=$1; shift; "$@" > "results/$name.log" 2>&1; echo "$(date +%H:%M) done $name" >> results/queue_main.log; }
run baselines_qwen3-4b-it_exl $P scripts/run_baselines.py --sim qwen3-4b-it --mode exl
run listwise_qwen3-4b-it $P scripts/run_listwise.py --sim qwen3-4b-it
run pipeline_demo_token $P scripts/demo_pipeline.py --sim qwen3-4b-it --mode token 9/10358 31/4954 24/2665 10/2848 12/7434 9/2857 18/7807 2/7503
run pipeline_demo_exl $P scripts/demo_pipeline.py --sim qwen3-4b-it --mode exl 9/10358 31/4954 24/2665 10/2848 12/7434 9/2857 18/7807 2/7503
run build_aug $P scripts/build_aug.py qwen3-4b-it
run sanity_qwen3-4b-it_aug_exl $P scripts/run_sanity.py --sim qwen3-4b-it --set aug --mode exl
run select_qwen3-4b-it $P scripts/run_select.py --sim qwen3-4b-it --gen qwen3-4b-it --n-items 12
run sanity_qwen3-4b-it_aug $P scripts/run_sanity.py --sim qwen3-4b-it --set aug
run contrastive_qwen3-4b-it $P scripts/run_contrastive.py --gen qwen3-4b-it --n-items 12
echo "$(date +%H:%M) QUEUE_FINAL_DONE" >> results/queue_main.log
