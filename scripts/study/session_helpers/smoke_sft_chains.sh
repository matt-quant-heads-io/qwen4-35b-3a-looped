#!/bin/bash
# Smoke of the study driver's SFT + stop-guard code paths: scripts/run_v3_recipe.sh with each adapter's
# RECIPE_EXTRA_SFT flags (exactly what scripts/run_kimi_study.sh passes), cut to 2 steps per stage by
# appending --steps/--ckpt-every/--val-every/--val-n overrides to the same variable (argparse keeps the
# last occurrence), on the Kimi-format smoke data.  The three chains run concurrently on the driver's
# GPU pairs, as phase_sft will.  Nothing here touches /dev/shm/runs/kimi_study or /dev/shm/data/v3_kimi.
set -uo pipefail
ROOT=/workspace/qwen4-35b-3a-looped
DATA=/dev/shm/data/_smoke_v3_kimi
RUNS_BASE=/dev/shm/runs/_smoke/sft
LOGS_BASE=/dev/shm/logs/_smoke_sft
SMOKE="--steps 2 --ckpt-every 1 --val-every 1 --val-n 2"
declare -A GPUS=([control]=0,1 [loop_t2]=2,3 [loop_t3]=4,5)
declare -A NCCL=([control]=29500 [loop_t2]=30500 [loop_t3]=31500)
declare -A EXTRA=([control]="--train-control-t1" [loop_t2]="--force-passes 2" [loop_t3]="--force-passes 3")
log() { echo "[smoke $(date -u +%T)] $*"; }
recipe() {  # recipe <adapter> <stage> [ckpt]
  local a="$1" stage="$2"; shift 2
  log "$a: recipe $stage $* (RECIPE_EXTRA_SFT='${EXTRA[$a]} $SMOKE', GPUs ${GPUS[$a]})"
  ( cd "$ROOT" && RUNS="$RUNS_BASE/$a" LOGS="$LOGS_BASE/$a" DATA="$DATA" GPUS="${GPUS[$a]}" NCCL_PORT_BASE="${NCCL[$a]}" \
      RECIPE_EXTRA_SFT="${EXTRA[$a]} $SMOKE" "$ROOT/scripts/run_v3_recipe.sh" "$stage" "$@" ) >> "$LOGS_BASE/$a/recipe.log" 2>&1
}
fake600() {  # fake600 <stage dir>: the next recipe stage resumes from ckpt_600; the smoke stage wrote ckpt_2
  cp -f "$1/ckpt_2.safetensors" "$1/ckpt_600.safetensors" && cp -f "$1/ckpt_2.json" "$1/ckpt_600.json"
}
show() { log "$1 $2: $(ls "$RUNS_BASE/$1/$2" 2>/dev/null | tr '\n' ' ')"; }
chain() {
  local a="$1" runs="$RUNS_BASE/$1"
  mkdir -p "$runs" "$LOGS_BASE/$a"
  case "$a" in
    control)
      recipe "$a" control-2k || { log "$a: control-2k FAILED"; return 1; }
      show "$a" control_t1_2k; fake600 "$runs/control_t1_2k" || return 1
      recipe "$a" control-4k || { log "$a: control-4k FAILED"; return 1; }
      show "$a" control_t1_4k
      recipe "$a" stopguard "$runs/control_t1_4k/ckpt_2.safetensors" || { log "$a: stopguard FAILED"; return 1; } ;;
    loop_t2|loop_t3)
      recipe "$a" stage1a || { log "$a: stage1a FAILED"; return 1; }
      show "$a" stage1a_2k; fake600 "$runs/stage1a_2k" || return 1
      recipe "$a" stage1b || { log "$a: stage1b FAILED"; return 1; }
      show "$a" stage1b_4k
      recipe "$a" stopguard "$runs/stage1b_4k/ckpt_2.safetensors" || { log "$a: stopguard FAILED"; return 1; } ;;
  esac
  show "$a" v31_stopguard
  log "$a: chain OK"
}
log "start; host RAM: $(free -g | awk '/Mem:/{print $7" GB available"}')"
chain control & p1=$!
chain loop_t2 & p2=$!
chain loop_t3 & p3=$!
rc=0
wait "$p1" || { rc=1; log "control chain FAILED"; }
wait "$p2" || { rc=1; log "loop_t2 chain FAILED"; }
wait "$p3" || { rc=1; log "loop_t3 chain FAILED"; }
echo
log "summary"
for a in control loop_t2 loop_t3; do
  for d in "$RUNS_BASE/$a"/*/; do
    s=$(basename "$d")
    echo "--- $a/$s: val.jsonl:"; cat "$d/val.jsonl" 2>/dev/null | cut -c1-240
    [ -e "$d/_resume_state.safetensors" ] && echo "    NOTE: _resume_state.safetensors still present"
  done
  echo "--- $a recipe.log tail:"; grep -E '^\[recipe\]' "$LOGS_BASE/$a/recipe.log" | tail -n 8
  echo "--- $a rank-0 key lines:"; grep -h -iE 'trainable|passes|control|resum|val |nll|Traceback|Error' "$LOGS_BASE/$a"/*_r0.log 2>/dev/null | grep -v '^\s*$' | cut -c1-200 | tail -n 14
done
log "done rc=$rc"
exit $rc
