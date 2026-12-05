#!/bin/bash
# Scratchpad helper (not in git). Runs the GLM-5.4-style arm (glm_t2) on the first GPU that frees among GPU 0 (stock real-key
# AutomationBench, pid P0) and GPU 6 (loop_t3 gpqa,ref sweep, pid P6), and queues the loopcd_t3 AutomationBench on the other.
# Chain on the chosen GPU: 2-step trainer smoke -> smoke checks (no error, ckpt_final, step-0 identity nll_t1 == nll_t2 == nll_t3,
# sidecar mode residual_refine + residual_gates tensors, the serving plugin loads it in mode=residual_refine and generates)
# -> full training (240 steps, study recipe) -> secure the adapter -> parity -> gpqa,hb,ref sweep.  glm_t2's AutomationBench and
# grading are queued separately once another GPU frees.
set -uo pipefail
cd /workspace/qwen4-35b-3a-looped || exit 2
export BENCH=/dev/shm/bench/adapter_study LOGS=/dev/shm/logs/adapter_study HF_HOME=/dev/shm/hf HF_HUB_OFFLINE=1
P0=552092; P6=534713
L=$LOGS; R=/dev/shm/runs/adapter_study; SM=/dev/shm/runs/_smoke/trainer_smoke_glm_t2
ts() { date -u +%FT%TZ; }
mem() { nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i "$1" | tr -d ' '; }
alive() { kill -0 "$1" 2>/dev/null; }
echo "[$(ts)] waiting for GPU 0 (pid $P0: stock AB) or GPU 6 (pid $P6: loop_t3 gpqa,ref sweep)"
while :; do
  G=""
  if ! alive $P0 && (( $(mem 0) < 1000 )); then G=0; OTHER=6; OPID=$P6
  elif ! alive $P6 && (( $(mem 6) < 1000 )); then G=6; OTHER=0; OPID=$P0; fi
  if [[ -n "$G" ]]; then sleep 20; (( $(mem $G) < 1000 )) && break; fi   # two idle readings 20 s apart
  sleep 60
done
echo "[$(ts)] GPU $G is free -> glm_t2 chain here; loopcd_t3 AutomationBench -> GPU $OTHER"
if alive "$OPID"; then
  GPU=$OTHER PORT=8009 STEPS=ab WAIT_PID=$OPID setsid nohup scripts/study/loopcd_arm.sh sweep 3 > "$L/queue_loopcd_t3_ab.log" 2>&1 < /dev/null &
else
  GPU=$OTHER PORT=8009 STEPS=ab setsid nohup scripts/study/loopcd_arm.sh sweep 3 > "$L/queue_loopcd_t3_ab.log" 2>&1 < /dev/null &
fi
sleep 5; echo "[$(ts)] loopcd_t3 AB queue: $(head -c 300 "$L/queue_loopcd_t3_ab.log")"

# ---- 1. trainer smoke (2 steps, eval every step, guard off)
[[ -e "$SM" ]] && { echo "[$(ts)] stale smoke dir $SM exists; moving aside"; mv "$SM" "$SM.old.$(date +%s)"; }
SMOKE=1 GPU=$G scripts/study/train_glm_arm.sh || { echo "[$(ts)] SMOKE LAUNCH FAILED"; exit 3; }
sleep 30
while pgrep -f "train_fp8_sft.py.*trainer_smoke_glm_t2" >/dev/null; do sleep 30; done
SL=$L/trainer_smoke_glm_t2.log
if grep -q -E '^Traceback|Error|ABORT' "$SL"; then echo "[$(ts)] SMOKE FAILED (errors in $SL):"; grep -E '^Traceback|Error|ABORT' "$SL" | tail -n 5 | cut -c1-240; exit 4; fi
[[ -f "$SM/ckpt_final_alesha_v3.safetensors" && -f "$SM/ckpt_final_alesha_v3.json" ]] || { echo "[$(ts)] SMOKE FAILED: no ckpt_final in $SM"; exit 4; }
/opt/vllm/bin/python -I - "$SL" "$SM" <<'PY' || { echo "[$(ts)] SMOKE FAILED: step-0 identity / sidecar / tensors"; exit 4; }
import json, re, sys
from safetensors import safe_open
log, sm = sys.argv[1], sys.argv[2]
m = re.search(r"\[val step 0\] (\{.*\})", open(log).read()); d = json.loads(m.group(1))
assert d["nll_base_t1"] == d["nll_t2"] == d["nll_t3"], d                      # zero gates + zero LoRA B: exact stock at every depth
assert "nll_anchor_only_t2" not in d and "state_gain_t2" not in d, d
print("step-0 identity OK:", d)
j = json.load(open(sm + "/ckpt_final_alesha_v3.json")); lc = j["loop_config"]
assert lc["mode"] == "residual_refine" and lc["mixer_layers"] == [] and j["T_max"] == 2 and lc["loop_cd_omega"] == 0.0, lc
with safe_open(sm + "/ckpt_final_alesha_v3.safetensors", "pt") as f:
    keys = list(f.keys()); rg = sorted(k for k in keys if k.startswith("residual_gates."))
    assert rg and not any(k.startswith("workspace_entry.") or ".mixer." in k for k in keys), (rg, keys[:5])
    g0 = f.get_tensor("residual_gates.0")
    assert tuple(g0.shape) == (8192,) and str(g0.dtype) == "torch.float32", (g0.shape, g0.dtype)
    print("sidecar + tensors OK:", len(keys), "tensors,", len(rg), "gate slots,", sum(1 for k in keys if k.endswith('.lora_b')), "lora_b; |g0| mean after 2 steps", float(g0.abs().mean()))
PY
chmod a+r "$SM"/ckpt_final_alesha_v3.*
echo "[$(ts)] serving smoke: the plugin loads the smoke adapter (mode=residual_refine) and generates 2 GPQA items"
CUDA_VISIBLE_DEVICES=$G /opt/vllm/bin/python -u bench/gpqa_diamond.py --arms "glm_smoke|looped|2|$SM/ckpt_final_alesha_v3.safetensors" --out /dev/shm/bench/_smoke_glm/gpqa --limit 2 > "$L/serve_smoke_glm_t2.log" 2>&1
rc=$?; grep -E 'Loaded [A-Za-z0-9_]* adapters|^\[gpqa\]|Traceback|Error' "$L/serve_smoke_glm_t2.log" | tail -n 6 | cut -c1-260
grep -q 'adapters from .*trainer_smoke_glm_t2.*mode=residual_refine' "$L/serve_smoke_glm_t2.log" && [[ $rc == 0 ]] || { echo "[$(ts)] SMOKE FAILED: serving (rc $rc), see $L/serve_smoke_glm_t2.log"; exit 4; }
echo "[$(ts)] SMOKE PASSED"

# ---- 2. full training
GPU=$G scripts/study/train_glm_arm.sh || { echo "[$(ts)] TRAIN LAUNCH FAILED"; exit 5; }
sleep 60
while pgrep -f "train_fp8_sft.py.*adapter_study/glm_t2" >/dev/null; do sleep 120; done
TL=$L/train_glm_t2.log
grep -E '^Traceback|BUDGET GUARD ABORT|PREFLIGHT ABORT|CUDA out of memory' "$TL" | tail -n 3 | cut -c1-240
[[ -f "$R/glm_t2/ckpt_best_alesha_v3.safetensors" && -f "$R/glm_t2/ckpt_final_alesha_v3.safetensors" ]] || { echo "[$(ts)] TRAINING DID NOT COMPLETE (guard abort or error), see $TL"; exit 5; }
chmod a+r "$R"/glm_t2/ckpt_*.safetensors "$R"/glm_t2/ckpt_*.json
/opt/vllm/bin/python -I -c 'import json,sys; j=json.load(open(sys.argv[1])); print("ckpt_best step", j.get("step"), "val", json.dumps({k: round(v,5) for k,v in (j.get("val") or {}).items()}))' "$R/glm_t2/ckpt_best_alesha_v3.json"
mkdir -p results/adapters_study/glm_t2 && cp -p "$R"/glm_t2/ckpt_best_alesha_v3.safetensors "$R"/glm_t2/ckpt_best_alesha_v3.json "$R"/glm_t2/ckpt_final_alesha_v3.json "$R"/glm_t2/launch_command.txt "$R"/glm_t2/metrics.jsonl results/adapters_study/glm_t2/ && echo "[$(ts)] adapter secured under results/adapters_study/glm_t2 (gitignored)"

# ---- 3. parity (trainer vs serving plugin, causality)
GPU=$G ADAPTER=glm_t2 scripts/study/parity.sh > "$L/parity_glm_t2.log" 2>&1; echo "[$(ts)] parity exit $?"
grep -E 'token-weighted|PARITY DONE|Loaded .* adapters' "$L/parity_glm_t2.log" | cut -c1-240

# ---- 4. generation sweep (AutomationBench + grading queued separately)
bench/run_arm_sweep.sh --arm "glm_t2|looped|2|$R/glm_t2/ckpt_best_alesha_v3.safetensors" --gpu "$G" --port 8011 --steps gpqa,hb,ref > "$L/sweep_glm_t2_gpqa_hb_ref.log" 2>&1
echo "[$(ts)] sweep exit $?"; tail -n 2 "$L/sweep_glm_t2_gpqa_hb_ref.log" | cut -c1-200
echo "[$(ts)] GLM CHAIN DONE on GPU $G (left: glm_t2 AutomationBench + llmgrade/hbgrade + second grader)"
