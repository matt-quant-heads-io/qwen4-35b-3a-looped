#!/bin/bash
# Scratchpad helper (not in git). Revision 3 of the Rapid-MLX ablation chain (2026-12-05 ~16:05 UTC; v2 smoke failed: top-k kernel k limit -> QSA arm redefined as abl_qsa8k, worker read-backs moved to the plugin extension). GPU 6 came free at 15:46 UTC
# when the loop_t3 reference sweep ended and stays free until the GLM chain's AutomationBench queue takes it (GLM_T2_READY, expected
# ~17:10 UTC). So: smoke on GPU 6 now; on a pass queue the WAIT_PID sweeps; profile rows on GPU 6 only while the GLM trainer is
# alive and at step <= 180 (>= ~30 min before GLM_T2_READY); then GPU 4 (after pid P4, the loopcd_t2 gpqa,hb,ref sweep): the
# remaining profile rows -> abl_nople gpqa,hb,ref sweep -> finish. No running job is touched.
set -uo pipefail
cd /workspace/qwen4-35b-3a-looped || exit 2
export BENCH=/dev/shm/bench/adapter_study LOGS=/dev/shm/logs/adapter_study HF_HOME=/dev/shm/hf HF_HUB_OFFLINE=1
P4=590873; P2=590853; P1=550378; P3=550393; PGLM=612864
L=$LOGS; R=/dev/shm/runs/adapter_study
ts() { date -u +%FT%TZ; }
mem() { nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i "$1" | tr -d ' '; }
alive() { kill -0 "$1" 2>/dev/null; }
glm_step() { tail -n 1 "$R/glm_t2/metrics.jsonl" 2>/dev/null | grep -o '"step": [0-9]*' | grep -o '[0-9]*$'; }
echo "[$(ts)] chain revision 3 starting: QSA arm abl_qsa8k (budget 8192, the top-k kernel limit), read-backs via the worker extension"
(( $(mem 6) < 1000 )) || { echo "[$(ts)] GPU 6 not free; aborting revision 2"; exit 3; }
echo "[$(ts)] GPU 6 free (loop_t3 reference sweep ended 15:46 UTC) -> ablation smoke on GPU 6 now"
GPU=6 scripts/study/ablation_arm.sh smoke || { echo "[$(ts)] ABLATION SMOKE FAILED; nothing queued (see $L/smoke_ablation.log)"; exit 4; }
echo "[$(ts)] smoke passed -> queue the QSA-8192 sweep on GPU 2 and both AutomationBench runs on GPUs 1/3"
if alive $P2; then GPU=2 PORT=8013 STEPS=gpqa,hb,ref WAIT_PID=$P2 setsid nohup scripts/study/ablation_arm.sh sweep qsa8k > "$L/queue_abl_qsa8k_sweep.log" 2>&1 < /dev/null &
else GPU=2 PORT=8013 STEPS=gpqa,hb,ref setsid nohup scripts/study/ablation_arm.sh sweep qsa8k > "$L/queue_abl_qsa8k_sweep.log" 2>&1 < /dev/null & fi
DENSE_SWEEP=$!
if alive $P1; then GPU=1 PORT=8014 STEPS=ab WAIT_PID=$P1 setsid nohup scripts/study/ablation_arm.sh sweep nople > "$L/queue_abl_nople_ab.log" 2>&1 < /dev/null &
else GPU=1 PORT=8014 STEPS=ab setsid nohup scripts/study/ablation_arm.sh sweep nople > "$L/queue_abl_nople_ab.log" 2>&1 < /dev/null & fi
if alive $P3; then GPU=3 PORT=8015 STEPS=ab WAIT_PID=$P3 setsid nohup scripts/study/ablation_arm.sh sweep qsa8k > "$L/queue_abl_qsa8k_ab.log" 2>&1 < /dev/null &
else GPU=3 PORT=8015 STEPS=ab setsid nohup scripts/study/ablation_arm.sh sweep qsa8k > "$L/queue_abl_qsa8k_ab.log" 2>&1 < /dev/null & fi
sleep 5; for f in queue_abl_qsa8k_sweep queue_abl_nople_ab queue_abl_qsa8k_ab; do echo "[$(ts)] $f: $(head -c 240 "$L/$f.log" | tr '\n' ' ')"; done
# decode-profile rows on GPU 6 while it is safely ours (GLM trainer alive and <= step 180, GLM_T2_READY absent, GPU free)
for row in stock nople qsa8k loop_t2 loop_t3 stock_mtp1; do
  [[ -f "$R/glm_t2/GLM_T2_READY" ]] && { echo "[$(ts)] GLM_T2_READY exists: GPU 6 belongs to the GLM AutomationBench queue; remaining rows go to GPU 4"; break; }
  st=$(glm_step)
  if ! alive $PGLM || [[ -z "$st" ]] || (( st > 180 )); then echo "[$(ts)] GLM trainer at step ${st:-?} or finished: leaving GPU 6; remaining rows go to GPU 4"; break; fi
  (( $(mem 6) < 1000 )) || { echo "[$(ts)] GPU 6 busy; remaining rows go to GPU 4"; break; }
  GPU=6 ARMS=$row scripts/study/ablation_arm.sh profile; echo "[$(ts)] profile row $row on GPU 6 exit $?"
done
echo "[$(ts)] waiting for GPU 4 (pid $P4: loopcd_t2 gpqa,hb,ref sweep) to finish"
while alive $P4 || (( $(mem 4) >= 1000 )); do sleep 60; done
sleep 20; (( $(mem 4) < 1000 )) || { echo "[$(ts)] GPU 4 busy again (another job took it); stopping"; exit 3; }
GPU=4 scripts/study/ablation_arm.sh profile; echo "[$(ts)] remaining profile rows on GPU 4 exit $?"
GPU=4 PORT=8012 STEPS=gpqa,hb,ref scripts/study/ablation_arm.sh sweep nople; echo "[$(ts)] abl_nople sweep exit $?"
scripts/study/ablation_arm.sh finish nople; echo "[$(ts)] abl_nople finish exit $? (log $L/finish_abl_nople.log)"
if [[ -f "$R/glm_t2/GLM_T2_READY" ]]; then (( $(mem 4) < 1000 )) && GPU=4 ARMS=glm_t2 scripts/study/ablation_arm.sh profile; fi
echo "[$(ts)] waiting for the abl_qsa8k gpqa,hb,ref sweep (pid $DENSE_SWEEP)"
while alive $DENSE_SWEEP; do sleep 120; done
scripts/study/ablation_arm.sh finish qsa8k; echo "[$(ts)] abl_qsa8k finish exit $? (log $L/finish_abl_qsa8k.log)"
echo "[$(ts)] ABLATION CHAIN DONE (AutomationBench runs of both ablation arms continue on GPUs 1/3: $L/queue_abl_nople_ab.log, $L/queue_abl_qsa8k_ab.log)"
