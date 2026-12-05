#!/bin/bash
# Scratchpad helper (not in git): once a loop arm's primary (DeepSeek) extraction summaries exist -- i.e. its gpqa+ref rows
# are complete and graded -- run the second grader's extraction for that arm (scripts/study/grade_second_judge.sh extract).
set -uo pipefail
cd /workspace/qwen4-35b-3a-looped || exit 2
B=/dev/shm/bench/adapter_study
ts() { date -u +%FT%TZ; }
rc=0
for T in 2 3; do
  f=$B/loop_t$T/ref_suites/aime_2025_official_loop_t$T.llm_summary.json
  n=0
  until [[ -f "$f" ]]; do sleep 120; n=$((n+1)); (( n % 15 == 0 )) && echo "[$(ts)] waiting for $f ($((n*2)) min)"; (( n > 360 )) && { echo "[$(ts)] gave up after 12 h"; rc=1; break; }; done
  [[ -f "$f" ]] || continue
  echo "[$(ts)] primary extraction for loop_t$T is there; second grader extraction for loop_t$T"
  scripts/study/grade_second_judge.sh extract "loop_t$T" || rc=1
done
echo "[$(ts)] SECOND JUDGE LOOP-ARM EXTRACTION DONE rc=$rc"
exit $rc
