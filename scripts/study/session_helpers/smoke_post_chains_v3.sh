#!/bin/bash
# Post-SFT smoke of the retargeted driver (installed in the main checkout): the driver's own post_chain per adapter, concurrently
# on the driver's GPU pairs -- Stage 2 rollouts with the Qwen3.8-Max judge as reward (--judge llm, key on stdin),
# smoke-sized rollouts/update (40 prompts x G=4, 2 steps), real 200-step stop-guard, secure().  The SFT smoke
# checkpoints (2-step adapters) stand in for the SFT adapters; DATA is the smoke pool built from the Qwen3.8-Max
# teacher smoke.  Earlier (Kimi-judged, killed) post outputs under the smoke tree are removed first.
#   usage: smoke_post_chains_v3.sh control loop_t2 loop_t3
WT=/workspace/qwen4-35b-3a-looped   # the MAIN checkout: vendored data symlinks, plugin install and sandbox link live there
export RUNS_BASE=/dev/shm/runs/_smoke/sft LOGS_BASE=/dev/shm/logs/_smoke_post_qwen ADAPTERS=/dev/shm/runs/_smoke/adapters_qwen
export DATA=/dev/shm/data/_smoke_v3_teacher
export RLVR_POOL=/dev/shm/data/v3_bugopt/rlvr_pool.jsonl
cd "$WT" || exit 2
source <(sed '/^case "\${1:-}" in/,$d' scripts/run_adapter_study.sh)
ROOT="$WT"   # sourced via process substitution, BASH_SOURCE is /dev/fd/N
set +e
SM_ROLL="${SM_ROLL:---num-prompts 40 --group-size 4}"   # override with more prompts when the smoke adapters pass every group (no mixed groups -> the driver refuses to update)
extra_rollouts() { local j="--judge llm --judge-workers 8 --api-key-stdin"
                   case "$1" in control) echo "--policy-control-t1 ${j} ${SM_ROLL}" ;; loop_t2) echo "--t2-prob 1.0 ${j} ${SM_ROLL}" ;; loop_t3) echo "--t2-prob 0.0 ${j} ${SM_ROLL}" ;; esac; }
extra_update()   { case "$1" in control) echo "--policy-control-t1 --steps 2 ${SM_ROLL}" ;; *) echo "--steps 2 ${SM_ROLL}" ;; esac; }
ADS=("$@"); (( ${#ADS[@]} )) || { echo "no adapters given"; exit 2; }
[[ -f "$DATA/sft_train_4k_curated.jsonl" && -f "$DATA/rlvr_pool.jsonl" ]] || { echo "smoke DATA $DATA incomplete"; exit 2; }
for a in "${ADS[@]}"; do
  rm -rf "$RUNS_BASE/$a/stage2_rlvr" "$RUNS_BASE/$a/v31_stopguard"; mkdir -p "$LOGS_BASE/$a"
  s="$(sft_ckpt "$a")"; d="$(dirname "$s")"
  [[ -f "$s" && -f "$d/SFT_ADAPTER_READY" ]] || { cp -f "$d/ckpt_2.safetensors" "$s" && cp -f "$d/ckpt_2.json" "${s%.safetensors}.json" && touch "$d/SFT_ADAPTER_READY"; } || { echo "prep failed for $a"; exit 2; }
done
rm -rf "$ADAPTERS"; mkdir -p "$ADAPTERS"
log "post smoke v3 start for ${ADS[*]}; ROOT=$ROOT; DATA=$DATA; judge pinned: $("$PY" -c 'import sys; sys.path.insert(0,"scripts"); import openrouter_client as c; print(c.JUDGE_MODEL, "@", c.JUDGE_PROVIDER, "effort", c.JUDGE_EFFORT)')"
t0=$SECONDS; pids=(); rc=0
for a in "${ADS[@]}"; do post_chain "$a" & pids+=($!); done
for i in "${!ADS[@]}"; do wait "${pids[$i]}"; r=$?; (( r == 0 )) || { rc=1; log "${ADS[$i]} post_chain FAILED rc=$r"; }; done
log "post chains finished in $(( (SECONDS - t0) / 60 )) min; rc=$rc"
echo; echo "== summary =="
for a in "${ADS[@]}"; do
  o="$RUNS_BASE/$a/stage2_rlvr"; sg="$RUNS_BASE/$a/v31_stopguard"
  echo "--- $a: $(ls "$o" 2>/dev/null | tr '\n' ' ')"
  echo "    judge: $("$PY" -I -c 'import json,sys; j=json.load(open(sys.argv[1])); print({k:j.get(k) for k in ("graded","agree","agreement_rate","exec_fallback","unparsed","precheck_fail","model","provider","effort")}); print("    by_tag:", {t:(v.get("graded"),v.get("judge_pass"),v.get("exec_pass")) for t,v in j.get("by_tag",{}).items()}); print("    cost:", j.get("client",{}).get("cost_usd"))' "$o/judge_summary.json" 2>&1 | tail -n 3)"
  echo "    rollouts log: $(grep -h -E 'reward source|mixed groups|baseline pass rate|Generated|Saved' "$LOGS_BASE/$a/stage2_rlvr_rollouts.log" 2>/dev/null | cut -c1-200 | tail -n 5 | tr '\n' '|')"
  echo "    Ts in rollouts: $("$PY" -I -c 'import json,sys,collections; c=collections.Counter(); [c.update([json.loads(l).get("T")]) for l in open(sys.argv[1]) if l.strip()]; print(dict(c))' "$o/rollouts_verified.jsonl" 2>&1 | tail -n 1)"
  echo "    rlvr_train.jsonl: $(cut -c1-160 "$o/rlvr_train.jsonl" 2>/dev/null | tr '\n' '|')"
  echo "    stop-guard: $(ls "$sg" 2>/dev/null | tr '\n' ' ')"
  echo "    stop-guard val.jsonl: $("$PY" -I -c 'import json,sys; rows=[json.loads(l) for l in open(sys.argv[1]) if l.strip()]; print([(r["step"], r["nll_d1"], r["nll_t2"], r["nll_t3"]) for r in rows])' "$sg/val.jsonl" 2>&1 | tail -n 1)"
  echo "    stop-guard Ts: $("$PY" -I -c 'import json,sys,collections; c=collections.Counter(); [c.update([tuple(json.loads(l)["Ts"])]) for l in open(sys.argv[1]) if l.strip()]; print(dict(c))' "$sg/train.jsonl" 2>&1 | tail -n 1); $("$PY" -I -c 'import json,sys; rows=[json.loads(l) for l in open(sys.argv[1]) if l.strip()]; print(len(rows), "steps,", round(sum(r["sec"] for r in rows)/60,1), "min of step time")' "$sg/train.jsonl" 2>&1 | tail -n 1)"
  echo "    final marker: $( [[ -f $sg/FINAL_ADAPTER_READY ]] && echo yes || echo no ); secured: $(ls "$ADAPTERS" | grep "^${a}__" | tr '\n' ' ')"
done
echo; echo "== recipe.log tails =="; for a in "${ADS[@]}"; do echo "--- $a"; grep -E '^\[recipe\]|Error|Traceback|FAILED' "$LOGS_BASE/$a/recipe.log" | tail -n 6 | cut -c1-200; done
echo; echo "== judge ledgers: model/provider/effort =="; for a in "${ADS[@]}"; do "$PY" -I -c 'import json,sys,collections; L=[json.loads(l) for l in open(sys.argv[1]) if l.strip()]; print(sys.argv[2], len(L), "calls", dict(collections.Counter((r.get("model"),r.get("provider"),r.get("provider_ok"),r.get("effort"),r.get("finish_reason")) for r in L)), "cost", round(sum(float(r.get("cost") or 0) for r in L),3))' "$RUNS_BASE/$a/stage2_rlvr/judge_ledger.jsonl" "$a" 2>&1 | tail -n 1; done
exit $rc
