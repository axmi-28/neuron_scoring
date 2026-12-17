#!/bin/bash
# Stop hook: block Claude from ending its turn until a deadline, reminding it to keep iterating.
# Escape hatch: touch .claude/hooks/ALLOW_STOP
DIR="$(cd "$(dirname "$0")" && pwd)"
[ -f "$DIR/ALLOW_STOP" ] && exit 0
DEADLINE=$(cat "$DIR/deadline_epoch" 2>/dev/null || echo 0)
NOW=$(date +%s)
if [ "$NOW" -lt "$DEADLINE" ]; then
  LEFT=$(( (DEADLINE - NOW) / 60 ))
  cat <<JSON
{"decision":"block","reason":"KEEP ITERATING: ~${LEFT} minutes remain in the autonomous neuron-scoring work session (deadline $(date -r $DEADLINE)). Do not end the turn. Check NOTES/progress log (docs/LOG.md), pick the next most valuable facet (new scoring method, ablation, robustness check, better metric validation, cost analysis, integration code, writeup), do it, commit+push, and continue. Only stop if the user's GPU/budget is exhausted AND all writeups are done."}
JSON
  exit 0
fi
exit 0
