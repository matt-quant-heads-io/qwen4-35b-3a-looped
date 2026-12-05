#!/bin/bash
# Second grader (author's instruction 2026-12-05 13:05 UTC: "Let's also run gpt 5.4 low reasoning as a grader too"): GPT-5.4
# at low reasoning effort -- the judge model and effort behind the official HealthBench Professional numbers -- grades
# everything the pinned study grader grades, as a separate, separately reported grading: every arm's HealthBench responses
# and the GPQA / MMLU-Pro-500 / AIME final-answer extraction. Profile `gpt54low` of scripts/openrouter_client.py (selected
# with STUDY_GRADER=gpt54low); same template, seeds and caps as the primary grader; key on stdin only. It writes into
# directories of its own next to the primary grader's, never over them:
#   $BENCH/healthbench_gpt54low/            symlinks to the responses files + grades / grader_calls / summaries / ledger
#   $BENCH/<arm>/gpqa_diamond_gpt54low/     symlink to the GPQA rows + the *.llm_* files
#   $BENCH/<arm>/ref_suites_gpt54low/       symlinks to the MMLU-Pro / AIME rows + the *.llm_* files
# What is already graded (summary present) is skipped, rows that do not exist yet are skipped with a message, so the script
# can be re-run until every arm is covered. Runs from the MAIN checkout; holds its own lock ($LOGS/.grading_gpt54low.lock).
#   Usage: scripts/study/grade_second_judge.sh [hb|extract|all] [arm ...]      (default: all stock loop_t2 loop_t3)
set -uo pipefail
cd /workspace/qwen4-35b-3a-looped || exit 2
export BENCH=${BENCH:-/dev/shm/bench/adapter_study} LOGS=${LOGS:-/dev/shm/logs/adapter_study}
PY=${PY:-/opt/vllm/bin/python}
WORKERS=${JUDGE_WORKERS:-48}
WHAT=${1:-all}; shift || true
case "$WHAT" in hb|extract|all) ;; *) echo "usage: $0 [hb|extract|all] [arm ...]"; exit 2 ;; esac
ARMS=("$@"); (( ${#ARMS[@]} )) || ARMS=(stock loop_t2 loop_t3)
ts() { date -u +%FT%TZ; }
. scripts/openrouter_env.sh
[[ -n "${OPENROUTER_API_KEY:-}" ]] || { echo "OPENROUTER_API_KEY is not set (put it in .env)"; exit 2; }
run_with_key() {   # $1 = log file; the rest = command. The key goes in on stdin and is scrubbed from the environment.
  local log=$1; shift
  mkdir -p "$(dirname "$log")"
  echo "=== $(ts) [second-judge] $*" >> "$log"
  printf '%s\n' "$OPENROUTER_API_KEY" | env -u OPENROUTER_API_KEY STUDY_GRADER=gpt54low "$@" 2>&1 | tee -a "$log"
  return "${PIPESTATUS[1]}"
}
exec 9>"$LOGS/.grading_gpt54low.lock"
flock -n 9 || { echo "[$(ts)] another second-judge grading holds $LOGS/.grading_gpt54low.lock; waiting"; flock 9; }
rc=0
if [[ "$WHAT" == hb || "$WHAT" == all ]]; then
  d="$BENCH/healthbench_gpt54low"; mkdir -p "$d"
  for a in "${ARMS[@]}"; do
    src="$BENCH/healthbench/healthbench_pro_$a.responses.jsonl"
    [[ -f "$src" ]] || { echo "[$(ts)] $a: no HealthBench responses yet ($src); skipped"; continue; }
    ln -sfn "$src" "$d/healthbench_pro_$a.responses.jsonl"
  done
  echo "[$(ts)] HealthBench with the second judge (gpt54low), arms: ${ARMS[*]}"
  run_with_key "$LOGS/bench_hb_grade_gpt54low.log" "$PY" -u bench/healthbench_pro.py grade --grader llm --api-key-stdin --judge-workers "$WORKERS" --out "$d" || rc=1
fi
if [[ "$WHAT" == extract || "$WHAT" == all ]]; then
  for a in "${ARMS[@]}"; do
    g="$BENCH/$a/gpqa_diamond_gpt54low"; src="$BENCH/$a/gpqa_diamond/gpqa_diamond_$a.jsonl"
    if [[ -f "$src" ]]; then
      mkdir -p "$g"; ln -sfn "$src" "$g/gpqa_diamond_$a.jsonl"
      run_with_key "$LOGS/bench_llmgrade_gpt54low_$a.log" "$PY" -u bench/llm_answer_grade.py --api-key-stdin --kind gpqa --rows "$g/gpqa_diamond_$a.jsonl" --workers "$WORKERS" || rc=1
    else
      echo "[$(ts)] $a: no GPQA rows yet ($src); skipped"
    fi
    r="$BENCH/$a/ref_suites_gpt54low"
    for s in mmlu_pro_500 aime_2024_official aime_2025_official; do
      src="$BENCH/$a/ref_suites/${s}_$a.jsonl"
      [[ -f "$src" ]] || { echo "[$(ts)] $a: no $s rows yet ($src); skipped"; continue; }
      mkdir -p "$r"; ln -sfn "$src" "$r/${s}_$a.jsonl"
      kind=mmlu_pro; [[ "$s" == aime* ]] && kind=aime
      run_with_key "$LOGS/bench_llmgrade_gpt54low_$a.log" "$PY" -u bench/llm_answer_grade.py --api-key-stdin --kind "$kind" --suite "$s" --rows "$r/${s}_$a.jsonl" --cache-dir "$BENCH/$a/ref_suites/_cache" --workers "$WORKERS" || rc=1
    done
  done
fi
echo "[$(ts)] SECOND JUDGE DONE ($WHAT; arms ${ARMS[*]}) rc=$rc"
exit $rc
