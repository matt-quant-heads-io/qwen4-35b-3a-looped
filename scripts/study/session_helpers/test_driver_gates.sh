#!/bin/bash
# Source scripts/run_kimi_study.sh's functions (dispatch stripped) with its paths pointed at the SFT smoke
# output, and run stage_complete / val_gate / secure / the per-adapter helpers against it.
export RUNS_BASE=/dev/shm/runs/_smoke/sft LOGS_BASE=/dev/shm/logs/_smoke_sft ADAPTERS=/dev/shm/runs/_smoke/adapters
cd /workspace/qwen4-35b-3a-looped || exit 2
source <(sed '/^case "\${1:-}" in/,$d' scripts/run_kimi_study.sh)
set +e
echo "== stage_complete =="
for d in control/control_t1_2k control/control_t1_4k control/v31_stopguard loop_t2/stage1a_2k loop_t2/stage1b_4k loop_t2/v31_stopguard loop_t3/stage1a_2k loop_t3/stage1b_4k loop_t3/v31_stopguard; do
  a=$(stage_complete "$RUNS_BASE/$d" 2 && echo yes || echo NO); b=$(stage_complete "$RUNS_BASE/$d" 600 && echo YES-unexpected || echo no); echo "  $d: step 2 -> $a ; step 600 -> $b"
done
echo "== val_gate (2-step smoke: 'did not improve' failures are expected; the identity and own-depth logic is what is under test) =="
val_gate control "$RUNS_BASE/control/control_t1_2k" first;  echo "  rc=$?"
val_gate loop_t2 "$RUNS_BASE/loop_t2/stage1a_2k" first;     echo "  rc=$?"
val_gate loop_t3 "$RUNS_BASE/loop_t3/stage1a_2k" first;     echo "  rc=$?"
val_gate loop_t2 "$RUNS_BASE/loop_t2/stage1b_4k" warm;      echo "  rc=$?"
val_gate loop_t3 "$RUNS_BASE/loop_t3/stage1b_4k" warm;      echo "  rc=$?"
val_gate control "$RUNS_BASE/control/v31_stopguard" warm;   echo "  rc=$?"
echo "== val_gate on a warm stage mislabelled 'first' (must fail the identity check) =="
val_gate loop_t2 "$RUNS_BASE/loop_t2/stage1b_4k" first;     echo "  rc=$?"
echo "== secure + assert_finite =="
( secure loop_t3 stage1b_4k ckpt_2 ); echo "  rc=$?"; ls -la "$ADAPTERS"
( secure loop_t3 stage1b_4k ckpt_2 ); echo "  second call (unchanged files, no copy expected) rc=$?"
echo "== helpers =="
for a in control loop_t2 loop_t3; do echo "  $a: sft_ckpt=$(sft_ckpt $a) final=$(final_ckpt $a) spec=$(arm_spec $a) extra_sft='$(extra_sft $a)' rollouts='$(extra_rollouts $a)' update='$(extra_update $a)' gpus=${GPUS[$a]} first=$(first_gpu $a) second=$(second_gpu $a)"; done
echo "  stock: spec=$(arm_spec stock) gpus=${GPUS[stock]}"
