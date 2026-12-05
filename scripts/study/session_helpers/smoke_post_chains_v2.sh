#!/bin/bash
# Same as smoke_post_chains.sh (the driver's own post_chain on the smoke tree, smoke-sized rollouts and
# update, real 200-step stop-guard), for the adapters given as arguments, run concurrently.
#   usage: smoke_post_chains_v2.sh control loop_t3
export RUNS_BASE=/dev/shm/runs/_smoke/sft LOGS_BASE=/dev/shm/logs/_smoke_sft ADAPTERS=/dev/shm/runs/_smoke/adapters
export DATA=/dev/shm/data/_smoke_v3_kimi
export RLVR_POOL=/dev/shm/data/v3_bugopt/rlvr_pool.jsonl
cd /workspace/qwen4-35b-3a-looped || exit 2
source <(sed '/^case "\${1:-}" in/,$d' scripts/run_kimi_study.sh)
ROOT=/workspace/qwen4-35b-3a-looped   # sourced via process substitution, BASH_SOURCE is /dev/fd/N; as a script ROOT resolves itself
set +e
SM_ROLL="--num-prompts 40 --group-size 4"
extra_rollouts() { local j="--judge kimi --judge-workers 8 --api-key-stdin"
                   case "$1" in control) echo "--policy-control-t1 ${j} ${SM_ROLL}" ;; loop_t2) echo "--t2-prob 1.0 ${j} ${SM_ROLL}" ;; loop_t3) echo "--t2-prob 0.0 ${j} ${SM_ROLL}" ;; esac; }
extra_update()   { case "$1" in control) echo "--policy-control-t1 --steps 2 ${SM_ROLL}" ;; *) echo "--steps 2 ${SM_ROLL}" ;; esac; }
ADS=("$@"); (( ${#ADS[@]} )) || { echo "no adapters given"; exit 2; }
for a in "${ADS[@]}"; do
  s="$(sft_ckpt "$a")"; d="$(dirname "$s")"
  [[ -f "$s" && -f "$d/SFT_ADAPTER_READY" ]] || { cp -f "$d/ckpt_2.safetensors" "$s" && cp -f "$d/ckpt_2.json" "${s%.safetensors}.json" && touch "$d/SFT_ADAPTER_READY"; } || { echo "prep failed for $a"; exit 2; }
done
log "post smoke v2 start for ${ADS[*]}; grader threads now $(ps -eLo user= | grep -c grader); sandbox cap in scripts/as_grader.sh: $(grep -o 'ulimit -u [0-9]*' scripts/as_grader.sh)"
t0=$SECONDS; pids=(); rc=0
for a in "${ADS[@]}"; do post_chain "$a" & pids+=($!); done
for i in "${!ADS[@]}"; do wait "${pids[$i]}"; r=$?; (( r == 0 )) || { rc=1; log "${ADS[$i]} post_chain FAILED rc=$r"; }; done
log "post chains finished in $(( (SECONDS - t0) / 60 )) min; rc=$rc"
echo; echo "== summary =="
for a in "${ADS[@]}"; do
  o="$RUNS_BASE/$a/stage2_rlvr"; sg="$RUNS_BASE/$a/v31_stopguard"
  echo "--- $a: $(ls "$o" 2>/dev/null | tr '\n' ' ')"
  echo "    judge: $(/opt/vllm/bin/python -I -c 'import json,sys; j=json.load(open(sys.argv[1])); print({k:j.get(k) for k in ("graded","agree","agreement_rate","exec_fallback","unparsed","precheck_fail","model","provider","effort")}); print("    by_tag:", {t:(v.get("graded"),v.get("judge_pass"),v.get("exec_pass")) for t,v in j.get("by_tag",{}).items()}); print("    cost:", j.get("client",{}).get("cost_usd"))' "$o/judge_summary.json" 2>&1 | tail -n 3)"
  echo "    rollouts log: $(grep -h -E 'mixed groups|baseline pass rate|Generated|Saved' "$LOGS_BASE/$a/stage2_rlvr_rollouts.log" 2>/dev/null | cut -c1-200 | tail -n 4 | tr '\n' '|')"
  echo "    Ts in rollouts: $(/opt/vllm/bin/python -I -c 'import json,sys,collections; c=collections.Counter(); [c.update([json.loads(l).get("T")]) for l in open(sys.argv[1]) if l.strip()]; print(dict(c))' "$o/rollouts_verified.jsonl" 2>&1 | tail -n 1)"
  echo "    rlvr_train.jsonl: $(cut -c1-160 "$o/rlvr_train.jsonl" 2>/dev/null | tr '\n' '|')"
  echo "    stop-guard: $(ls "$sg" 2>/dev/null | tr '\n' ' ')"
  echo "    stop-guard val.jsonl: $(/opt/vllm/bin/python -I -c 'import json,sys; rows=[json.loads(l) for l in open(sys.argv[1]) if l.strip()]; print([(r["step"], r["nll_d1"], r["nll_t2"], r["nll_t3"]) for r in rows])' "$sg/val.jsonl" 2>&1 | tail -n 1)"
  echo "    stop-guard Ts: $(/opt/vllm/bin/python -I -c 'import json,sys,collections; c=collections.Counter(); [c.update([tuple(json.loads(l)["Ts"])]) for l in open(sys.argv[1]) if l.strip()]; print(dict(c))' "$sg/train.jsonl" 2>&1 | tail -n 1); $(/opt/vllm/bin/python -I -c 'import json,sys; rows=[json.loads(l) for l in open(sys.argv[1]) if l.strip()]; print(len(rows), "steps,", round(sum(r["sec"] for r in rows)/60,1), "min of step time")' "$sg/train.jsonl" 2>&1 | tail -n 1)"
  echo "    final marker: $( [[ -f $sg/FINAL_ADAPTER_READY ]] && echo yes || echo no ); secured: $(ls "$ADAPTERS" | grep "^${a}__" | tr '\n' ' ')"
done
echo; echo "== recipe.log tails =="; for a in "${ADS[@]}"; do echo "--- $a"; grep -E '^\[recipe\]|Error|Traceback|FAILED' "$LOGS_BASE/$a/recipe.log" | tail -n 6 | cut -c1-200; done
exit $rc
