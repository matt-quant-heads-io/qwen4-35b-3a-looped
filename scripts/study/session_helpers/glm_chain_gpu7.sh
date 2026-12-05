#!/bin/bash
# Scratchpad helper (not in git). Runs the GLM-5.4-style arm (glm_t2) on GPU 7, freed on the author's order of 2026-12-05 ~14:40 UTC
# ("Gpu7 now": the superseded placeholder-key loop_t3 AutomationBench run there was stopped). Chain: 2-step trainer smoke -> smoke
# checks (no error, ckpt_final, step-0 identity nll_t1 == nll_t2 == nll_t3, sidecar mode residual_refine + residual_gates tensors,
# the serving plugin loads it in mode=residual_refine and generates) -> full training (240 steps, study recipe) -> secure the adapter
# -> READY marker + queue glm_t2's AutomationBench on GPU 6 (behind the loop_t3 reference sweep there) -> parity -> gpqa,hb,ref sweep.
set -uo pipefail
cd /workspace/qwen4-35b-3a-looped || exit 2
export BENCH=/dev/shm/bench/adapter_study LOGS=/dev/shm/logs/adapter_study HF_HOME=/dev/shm/hf HF_HUB_OFFLINE=1
G=7; P6=534713
L=$LOGS; R=/dev/shm/runs/adapter_study; SM=/dev/shm/runs/_smoke/trainer_smoke_glm_t2
ts() { date -u +%FT%TZ; }
mem() { nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i "$1" | tr -d ' '; }
alive() { kill -0 "$1" 2>/dev/null; }
(( $(mem $G) < 1000 )) || { echo "[$(ts)] GPU $G is not free ($(mem $G) MiB); refusing"; exit 3; }
echo "[$(ts)] GPU $G free -> glm_t2 chain starts here"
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
touch "$R/glm_t2/GLM_T2_READY"
if alive $P6; then W=(--wait-pid $P6); else W=(); fi
setsid nohup bench/run_arm_sweep.sh --arm "glm_t2|looped|2|$R/glm_t2/ckpt_best_alesha_v3.safetensors" --gpu 6 --port 8012 --steps ab "${W[@]}" > "$L/sweep_glm_t2_ab.log" 2>&1 < /dev/null &
echo "[$(ts)] glm_t2 AutomationBench queued on GPU 6 (pid $!; waits for pid $P6 if alive, then two idle GPU readings); log $L/sweep_glm_t2_ab.log"
# ---- 3. parity (trainer vs serving plugin, causality)
GPU=$G ADAPTER=glm_t2 scripts/study/parity.sh > "$L/parity_glm_t2.log" 2>&1; echo "[$(ts)] parity exit $?"
grep -E 'token-weighted|PARITY DONE|Loaded .* adapters' "$L/parity_glm_t2.log" | cut -c1-240

# ---- 4. generation sweep (AutomationBench + grading queued separately)
bench/run_arm_sweep.sh --arm "glm_t2|looped|2|$R/glm_t2/ckpt_best_alesha_v3.safetensors" --gpu "$G" --port 8011 --steps gpqa,hb,ref > "$L/sweep_glm_t2_gpqa_hb_ref.log" 2>&1
echo "[$(ts)] sweep exit $?"; tail -n 2 "$L/sweep_glm_t2_gpqa_hb_ref.log" | cut -c1-200
echo "[$(ts)] GLM CHAIN DONE on GPU $G (left: glm_t2 AutomationBench + llmgrade/hbgrade + second grader)"
