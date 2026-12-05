#!/bin/bash
# Scratchpad helper (not in git). Runs the Rapid-MLX ablation (scripts/study/ablation_arm.sh) as GPUs free up, without
# stopping any running job:
#   GPU 4  (after pid P4, the loopcd_t2 gpqa,hb,ref sweep):  smoke -> decode profiles -> abl_nople gpqa,hb,ref sweep -> finish
#   GPU 2  (after pid P2, the loopcd_t3 gpqa,hb,ref sweep):  abl_denseqsa gpqa,hb,ref sweep -> finish      (queued once the smoke passed)
#   GPU 1  (after pid P1, the loop_t2 real-key AutomationBench):  abl_nople AutomationBench                  (queued once the smoke passed)
#   GPU 3  (after pid P3, the loop_t3 real-key AutomationBench):  abl_denseqsa AutomationBench               (queued once the smoke passed)
# If the smoke fails the chain stops before any benchmark and reports (the dense-budget kernels are the untested part).
set -uo pipefail
cd /workspace/qwen4-35b-3a-looped || exit 2
export BENCH=/dev/shm/bench/adapter_study LOGS=/dev/shm/logs/adapter_study HF_HOME=/dev/shm/hf HF_HUB_OFFLINE=1
P4=590873; P2=590853; P1=550378; P3=550393
L=$LOGS; R=/dev/shm/runs/adapter_study
ts() { date -u +%FT%TZ; }
mem() { nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i "$1" | tr -d ' '; }
alive() { kill -0 "$1" 2>/dev/null; }
echo "[$(ts)] waiting for GPU 4 (pid $P4: loopcd_t2 gpqa,hb,ref sweep) to finish"
while alive $P4 || (( $(mem 4) >= 1000 )); do sleep 60; done
sleep 20; (( $(mem 4) < 1000 )) || { echo "[$(ts)] GPU 4 busy again (another job took it); stopping"; exit 3; }
echo "[$(ts)] GPU 4 free -> ablation smoke"
GPU=4 scripts/study/ablation_arm.sh smoke || { echo "[$(ts)] ABLATION SMOKE FAILED; nothing queued (see $L/smoke_ablation.log)"; exit 4; }
echo "[$(ts)] smoke passed -> queue the dense-QSA sweep on GPU 2 and both AutomationBench runs on GPUs 1/3, then profile on GPU 4"
if alive $P2; then GPU=2 PORT=8013 STEPS=gpqa,hb,ref WAIT_PID=$P2 setsid nohup scripts/study/ablation_arm.sh sweep denseqsa > "$L/queue_abl_denseqsa_sweep.log" 2>&1 < /dev/null &
else GPU=2 PORT=8013 STEPS=gpqa,hb,ref setsid nohup scripts/study/ablation_arm.sh sweep denseqsa > "$L/queue_abl_denseqsa_sweep.log" 2>&1 < /dev/null & fi
DENSE_SWEEP=$!
if alive $P1; then GPU=1 PORT=8014 STEPS=ab WAIT_PID=$P1 setsid nohup scripts/study/ablation_arm.sh sweep nople > "$L/queue_abl_nople_ab.log" 2>&1 < /dev/null &
else GPU=1 PORT=8014 STEPS=ab setsid nohup scripts/study/ablation_arm.sh sweep nople > "$L/queue_abl_nople_ab.log" 2>&1 < /dev/null & fi
if alive $P3; then GPU=3 PORT=8015 STEPS=ab WAIT_PID=$P3 setsid nohup scripts/study/ablation_arm.sh sweep denseqsa > "$L/queue_abl_denseqsa_ab.log" 2>&1 < /dev/null &
else GPU=3 PORT=8015 STEPS=ab setsid nohup scripts/study/ablation_arm.sh sweep denseqsa > "$L/queue_abl_denseqsa_ab.log" 2>&1 < /dev/null & fi
sleep 5; for f in queue_abl_denseqsa_sweep queue_abl_nople_ab queue_abl_denseqsa_ab; do echo "[$(ts)] $f: $(head -c 240 "$L/$f.log" | tr '\n' ' ')"; done
GPU=4 scripts/study/ablation_arm.sh profile; echo "[$(ts)] profile step exit $?"
GPU=4 PORT=8012 STEPS=gpqa,hb,ref scripts/study/ablation_arm.sh sweep nople; echo "[$(ts)] abl_nople sweep exit $?"
scripts/study/ablation_arm.sh finish nople; echo "[$(ts)] abl_nople finish exit $? (log $L/finish_abl_nople.log)"
# the glm_t2 profile row, once its adapter exists (the GLM chain on GPU 7 writes GLM_T2_READY after training)
if [[ -f "$R/glm_t2/GLM_T2_READY" ]]; then (( $(mem 4) < 1000 )) && GPU=4 ARMS=glm_t2 scripts/study/ablation_arm.sh profile; fi
echo "[$(ts)] waiting for the abl_denseqsa gpqa,hb,ref sweep (pid $DENSE_SWEEP)"
while alive $DENSE_SWEEP; do sleep 120; done
scripts/study/ablation_arm.sh finish denseqsa; echo "[$(ts)] abl_denseqsa finish exit $? (log $L/finish_abl_denseqsa.log)"
echo "[$(ts)] ABLATION CHAIN DONE (AutomationBench runs of both ablation arms continue on GPUs 1/3: $L/queue_abl_nople_ab.log, $L/queue_abl_denseqsa_ab.log)"
