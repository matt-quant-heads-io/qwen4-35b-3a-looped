#!/bin/bash
# Scratchpad helper (not in git). Re-grade, with the pinned grader (scripts/openrouter_client.py: DeepSeek V4.1 Flash 1017 @
# Google), the stock arm's answer extraction (GPQA / MMLU-Pro-500 / AIME 2024+2025) and every HealthBench responses file
# that has no summary (stock, loop_t2, loop_t3 after the Qwen3.8-Max gradings were moved to */_superseded_grader_qwen3.8max/).
# Runs from the MAIN checkout inside the study tree (BENCH/LOGS exported!), under the shared grading lock, key on stdin only.
set -uo pipefail
cd /workspace/qwen4-35b-3a-looped || exit 2
export BENCH=/dev/shm/bench/adapter_study LOGS=/dev/shm/logs/adapter_study
ts() { date -u +%FT%TZ; }
exec 9>"$LOGS/.grading.lock"
flock -n 9 || { echo "[$(ts)] another grader holds $LOGS/.grading.lock; waiting"; flock 9; }
echo "[$(ts)] RELAUNCH (BENCH=$BENCH LOGS=$LOGS): grading lock acquired; llmgrade stock"
bench/run_arm_sweep.sh --arm "stock|stock|1|none" --gpu 2 --steps llmgrade; rc1=$?
echo "[$(ts)] llmgrade stock rc=$rc1"
# the bracket keeps this pattern from matching any shell whose argv quotes this script's text
while pgrep -f 'healthbench_pro.py g[e]nerate' >/dev/null; do echo "[$(ts)] a HealthBench generation is still running; hbgrade waits"; sleep 300; done
echo "[$(ts)] hbgrade (every responses file without a summary)"
bench/run_arm_sweep.sh --arm "stock|stock|1|none" --gpu 2 --steps hbgrade; rc2=$?
echo "[$(ts)] REGRADE DONE llmgrade rc=$rc1 hbgrade rc=$rc2"
ls "$BENCH"/stock/gpqa_diamond/ "$BENCH"/stock/ref_suites/ "$BENCH"/healthbench/ 2>/dev/null | grep -E 'llm_summary|healthbench_pro_.*\.summary\.json'
exit $(( rc1 != 0 || rc2 != 0 ))
