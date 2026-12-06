#!/usr/bin/env bash
# Open-channel loop-depth study (stock vs T=2 vs T=3): unattended, idempotent driver. Run it from the MAIN checkout:
#
#   cd /workspace/qwen4-35b-3a-looped && setsid nohup scripts/run_adapter_study.sh all >> /dev/shm/logs/adapter_study/driver.log 2>&1 < /dev/null &
#
# Stages (each skips work whose outputs already exist, judged from the stage's own files, and stops on a failed gate):
#   distill  scripts/study/launch_self_distill.sh: the STOCK model (vLLM, 7 shards on GPUs 0-6) solves the prompt pool with
#            execution-verified best-of-3 thinking rollouts plus direct rows; finish_self_distill.sh concatenates the shards
#            and writes the manifest (rows, tokens, SHA-256).
#   data     scripts/study/build_rows_and_anchors.sh: rows.jsonl (1,220 think + 380 direct caps, 48 val, 280 ret, seed 42)
#            and the boundary-12 anchor store both arms read.
#   smoke    SMOKE=1 T=3 scripts/study/train_arm.sh: two trainer steps; gate = step-0 identity (every depth equals
#            nll_base_t1), finite losses, checkpoints written, no traceback.
#   train    the T=2 and T=3 arms concurrently (scripts/study/train_arm.sh, one GPU each, identical flags except the depth);
#            finish_training.sh waits; gate per arm = ckpt_best + sidecar, finite losses, 240 steps, no budget-guard abort,
#            held-out NLL at the arm's own depth below the base model at the selected step.
#   parity   scripts/study/parity.sh for loop_t2 and loop_t3, one after the other on one GPU.
#   bench    the stock sweeps (gpqa,ref | hb,ab on two GPUs) unless present, the loop arms through bench_loop_arms.sh (two
#            GPUs per arm, the same split), then finish_bench.sh (llmgrade per arm, hbgrade once).
#   results  scripts/study/strict_rescore.sh (the published headline table's cells), scripts/fill_protocol.py --write, scripts/make_results.py and
#            scripts/study/launch_kit.py (results/launch: the launch artefacts drawn from the same data).
#   publish  scripts/study/publish_hf.sh: adapters + results + model card to the Hugging Face repo (NOT part of all;
#            DRY_RUN=1 stages and lists without uploading).
#   all      distill data smoke train parity bench results          status   print what exists
#   gate <T> the train stage's gate for one arm (used with scripts/study/bench_one_arm.sh when one arm finishes first)
# GPU plan (8 GPUs): distill 0-6 | data 6 | smoke 5 | train T=2 on 0, T=3 on 1 | parity 2 | stock sweeps 6,7 (may run while
# the arms train) | loop sweeps T=2 on 0,2 and T=3 on 1,3. Override with DATA_GPU SMOKE_GPU GPU_T2 GPU_T3 PARITY_GPU
# STOCK_GPUS LOOP_GPUS_T2 LOOP_GPUS_T3.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PY=/opt/vllm/bin/python
D=/dev/shm/data/self_distill; A=/dev/shm/data/anchors_b12; R=/dev/shm/runs/adapter_study; L=/dev/shm/logs/adapter_study
BENCH=/dev/shm/bench/adapter_study; P=/dev/shm/bench/parity; SMOKE_OUT=/dev/shm/runs/_smoke/trainer_smoke_t3
DATA_GPU=${DATA_GPU:-6}; SMOKE_GPU=${SMOKE_GPU:-5}; GPU_T2=${GPU_T2:-0}; GPU_T3=${GPU_T3:-1}; PARITY_GPU=${PARITY_GPU:-2}
STOCK_GPUS=${STOCK_GPUS:-6,7}; LOOP_GPUS_T2=${LOOP_GPUS_T2:-0,2}; LOOP_GPUS_T3=${LOOP_GPUS_T3:-1,3}
export HF_HOME=/dev/shm/hf HF_HUB_OFFLINE=1
mkdir -p "$L" "$R"

log() { echo "[study] $(date -u +%Y-%m-%dT%H:%M:%SZ) $*"; }
die() { log "ERROR: $*"; exit 1; }
no_proc() { ! pgrep -f "$1" >/dev/null; }
wait_for() {  # wait_for <test-command...>; reports every 10 min
  local last=-600
  until "$@"; do
    if (( SECONDS - last >= 600 )); then log "waiting: $*"; last=$SECONDS; fi
    sleep 60
  done
}
jq1() { "$PY" -I -c "import json,sys; m=json.load(open(sys.argv[1])); $2" "$1"; }

# ------------------------------------------------------------------------------------------------------------ distill
distill_complete() {
  [[ -s "$D/sft_verified_qwen4_35b.jsonl" && -f "$D/manifest.json" ]] \
    && jq1 "$D/manifest.json" 'sys.exit(0 if m.get("finished_utc") and m.get("rows_total") else 1)'
}
phase_distill() {
  if distill_complete; then log "distill: $D complete; skipping"; return 0; fi
  if no_proc 'distill_qwen4_35b_trace[s].py'; then
    [[ -e "$D/shard0.jsonl" ]] && die "distill: shards exist, no distillation runs and the manifest is unfinished -- inspect $D and $L/self_distill_shard*.log"
    ( cd "$ROOT" && scripts/study/launch_self_distill.sh ) || die "distill: launch failed"
  else
    log "distill: shards are running; waiting for them"
  fi
  ( cd "$ROOT" && scripts/study/finish_self_distill.sh ) || die "distill: finish_self_distill.sh failed"
  distill_complete || die "distill: manifest still unfinished"
  log "distill: $(jq1 "$D/manifest.json" 'print(m["rows_total"], "rows", m["rows_by_mode"], m["tokens_total"], "tokens, sha256", m["output_sha256"][:16])')"
}

# ------------------------------------------------------------------------------------------------------------ data
data_complete() { [[ -f "$D/rows_summary.json" && -f "$D/anchors_summary.json" && -d "$A" ]]; }
phase_data() {
  distill_complete || die "data: the distillation is not complete"
  if data_complete; then log "data: rows + anchors complete; skipping"; return 0; fi
  [[ -d "$A" ]] && die "data: $A exists without anchors_summary.json (an unfinished build) -- inspect $L/produce_anchors.log"
  ( cd "$ROOT" && GPU=$DATA_GPU scripts/study/build_rows_and_anchors.sh ) || die "data: build_rows_and_anchors.sh failed"
  data_complete || die "data: summaries missing after the build"
  log "data: $(jq1 "$D/rows_summary.json" 'print(m["rows"], "rows", m["by_bucket"], m["tokens_total"], "tokens")'); anchors: $(jq1 "$D/anchors_summary.json" 'print(m["entries"], "entries", m["by_bucket"], round(m["bytes"]/2**30, 1), "GiB")')"
}

# ------------------------------------------------------------------------------------------------------------ smoke
smoke_complete() { [[ -f "$SMOKE_OUT/ckpt_final_alesha_v3.safetensors" && -f "$SMOKE_OUT/metrics.jsonl" ]]; }
smoke_gate() {
  "$PY" -I - "$SMOKE_OUT/metrics.jsonl" "$L/trainer_smoke_t3.log" <<'PY'
import json, math, re, sys
rows = [json.loads(l) for l in open(sys.argv[1]) if l.strip()]
log = open(sys.argv[2], errors="replace").read()
assert "Traceback" not in log, "traceback in the smoke log"
m = re.search(r"^\[val step 0\] (\{.*\})$", log, re.M)
assert m, "no '[val step 0]' line in the smoke log"
v0 = json.loads(m.group(1))
base, t2, t3 = (float(v0[k]) for k in ("nll_base_t1", "nll_t2", "nll_t3"))
assert all(math.isfinite(x) for x in (base, t2, t3)), f"non-finite step-0 values {v0}"
dev = max(abs(t2 - base), abs(t3 - base))
print(f"[gate] smoke step 0: nll_base_t1 {base:.5f} nll_t2 {t2:.5f} nll_t3 {t3:.5f} (largest deviation from the identity {dev:.2e})")
assert dev < 1e-3, "the zero adapter is not an identity at step 0"
losses = [(int(r["step"]), float(r["loss"])) for r in rows if r.get("loss") is not None]
assert losses and max(s for s, _ in losses) >= 2, f"fewer than 2 training steps logged: {losses}"
assert all(math.isfinite(x) for _, x in losses), f"non-finite loss: {losses}"
print(f"[gate] smoke: {len(losses)} training steps, losses finite, ckpt_final written; PASS")
PY
}
phase_smoke() {
  data_complete || die "smoke: the data stage is not complete"
  if smoke_complete; then log "smoke: present; skipping the run"; else
    [[ -d "$SMOKE_OUT" ]] && die "smoke: $SMOKE_OUT exists without ckpt_final -- inspect $L/trainer_smoke_t3.log and remove it to re-run"
    ( cd "$ROOT" && SMOKE=1 T=3 GPU=$SMOKE_GPU scripts/study/train_arm.sh ) || die "smoke: launch failed"
    sleep 30; wait_for no_proc 'train_fp8_sft.py.*trainer_smoke_t3'
  fi
  smoke_complete || die "smoke: ckpt_final missing (see $L/trainer_smoke_t3.log)"
  smoke_gate || die "smoke: gate failed"
}

# ------------------------------------------------------------------------------------------------------------ train
arm_complete() { [[ -f "$R/loop_t$1/ckpt_final_alesha_v3.safetensors" && -f "$R/loop_t$1/ckpt_best_alesha_v3.safetensors" && -f "$R/loop_t$1/ckpt_best_alesha_v3.json" ]]; }
arm_gate() {  # arm_gate <T>
  "$PY" -I - "$R/loop_t$1" "$L/train_loop_t$1.log" "$1" <<'PY'
import json, math, sys
from pathlib import Path
d, log, T = Path(sys.argv[1]), open(sys.argv[2], errors="replace").read(), int(sys.argv[3])
assert "BUDGET GUARD ABORT" not in log, "the budget guard aborted this arm (loop gain at its own depth below 0.001 at step 60)"
assert "Traceback" not in log, "traceback in the training log"
rows = [json.loads(l) for l in open(d / "metrics.jsonl") if l.strip()]
losses = [float(r["loss"]) for r in rows if r.get("loss") is not None]
assert losses and all(math.isfinite(x) for x in losses), "missing or non-finite losses"
assert max(int(r["step"]) for r in rows) >= 240, "fewer than 240 steps logged"
side = json.load(open(d / "ckpt_best_alesha_v3.json"))
v = side.get("val") or {}
base, own, gain = float(v["nll_base_t1"]), float(v[f"nll_t{T}"]), float(v[f"loop_gain_t{T}"])
print(f"[gate] loop_t{T}: ckpt_best step {side.get('step')}: nll_base_t1 {base:.5f} nll_t{T} {own:.5f} loop_gain_t{T} {gain:+.5f}; "
      f"{len(losses)} steps, last loss {losses[-1]:.4f}")
assert math.isfinite(own) and own < base, f"nll_t{T} at the selected step does not improve on the base model"
print(f"[gate] loop_t{T}: PASS")
PY
}
phase_train() {
  { smoke_complete && smoke_gate >/dev/null; } || die "train: the smoke gate has not passed"
  local T g
  for T in 2 3; do
    if arm_complete "$T"; then log "train: loop_t$T complete; skipping"; continue; fi
    if ! no_proc "train_fp8_sft.py.*adapter_study/loop_t$T( |$)"; then log "train: loop_t$T is running"; continue; fi
    [[ -d "$R/loop_t$T" ]] && die "train: $R/loop_t$T exists without ckpt_final and no trainer runs -- inspect $L/train_loop_t$T.log"
    g=GPU_T$T
    ( cd "$ROOT" && T=$T GPU=${!g} scripts/study/train_arm.sh ) || die "train: launch of loop_t$T failed"
    sleep 20
  done
  ( cd "$ROOT" && scripts/study/finish_training.sh ) || log "train: finish_training.sh reported a problem"
  for T in 2 3; do arm_complete "$T" || die "train: loop_t$T incomplete"; arm_gate "$T" || die "train: loop_t$T gate failed"; done
}

# ------------------------------------------------------------------------------------------------------------ parity
parity_complete() { [[ -f "$P/summary_$1.json" ]]; }
phase_parity() {
  data_complete || die "parity: the anchor store is missing"
  local a
  for a in loop_t2 loop_t3; do
    if parity_complete "$a"; then log "parity: $a present; skipping"; continue; fi
    arm_complete "${a#loop_t}" || die "parity: $a is not trained yet"
    ( cd "$ROOT" && GPU=$PARITY_GPU ADAPTER=$a scripts/study/parity.sh ) >> "$L/parity_$a.driver.log" 2>&1 || die "parity: $a failed (see $L/parity_$a.driver.log)"
    parity_complete "$a" || die "parity: summary for $a missing"
    log "parity: $a done: $(grep -E '^\| (stock|loop_t[23]) ' "$L/parity_$a.driver.log" | cut -c1-200 | tr '\n' ';')"
  done
}

# ------------------------------------------------------------------------------------------------------------ bench
gen_complete() {  # gen_complete <tag>: the four generation steps of one arm
  [[ -f "$BENCH/$1/gpqa_diamond/gpqa_diamond_$1.summary.json" && -f "$BENCH/$1/automationbench/automationbench_$1.summary.json" \
     && -f "$BENCH/healthbench/healthbench_pro_$1.responses.jsonl" ]] && (( $(ls "$BENCH/$1"/ref_suites/*_"$1".summary.json 2>/dev/null | wc -l) >= 9 ))
}
graded_complete() {  # graded_complete <tag>: llmgrade (gpqa, mmlu_pro_500, aime x2) + hbgrade summaries
  [[ -f "$BENCH/$1/gpqa_diamond/gpqa_diamond_$1.llm_summary.json" && -f "$BENCH/healthbench/healthbench_pro_$1.summary.json" ]] \
    && (( $(ls "$BENCH/$1"/ref_suites/{mmlu_pro_500,aime_2024_official,aime_2025_official}_"$1".llm_summary.json 2>/dev/null | wc -l) == 3 ))
}
phase_bench() {
  local T i
  for T in 2 3; do arm_complete "$T" || die "bench: loop_t$T is not trained"; done
  if gen_complete stock; then log "bench: stock generation present"; else
    if no_proc 'run_arm_sweep.sh --arm stock'; then
      mkdir -p "$BENCH"
      ( cd "$ROOT" && BENCH=$BENCH LOGS=$L setsid nohup bench/run_arm_sweep.sh --arm "stock|stock|1|none" --gpu "${STOCK_GPUS%%,*}" --port 8007 --steps gpqa,ref > "$L/sweep_stock_gpqa_ref.log" 2>&1 < /dev/null & )
      ( cd "$ROOT" && BENCH=$BENCH LOGS=$L setsid nohup bench/run_arm_sweep.sh --arm "stock|stock|1|none" --gpu "${STOCK_GPUS##*,}" --port 8007 --steps hb,ab > "$L/sweep_stock_hb_ab.log" 2>&1 < /dev/null & )
      log "bench: stock sweeps launched on GPUs $STOCK_GPUS"
    else log "bench: stock sweeps are running elsewhere; waiting"; fi
    sleep 30; wait_for no_proc 'run_arm_sweep.sh --arm stock'
    for i in $(seq 1 30); do gen_complete stock && break; sleep 10; done   # finish_stock_sweeps.sh may still be moving the results in
    gen_complete stock || die "bench: stock generation incomplete under $BENCH/stock"
  fi
  if gen_complete loop_t2 && gen_complete loop_t3; then log "bench: loop-arm generation present"; else
    if no_proc 'run_arm_sweep.sh --arm loop_t'; then
      ( cd "$ROOT" && GPUS_T2=$LOOP_GPUS_T2 GPUS_T3=$LOOP_GPUS_T3 scripts/study/bench_loop_arms.sh ) || die "bench: launch of the loop-arm sweeps failed"
    else log "bench: loop-arm sweeps are running; waiting"; fi
  fi
  ( cd "$ROOT" && scripts/study/finish_bench.sh ) || die "bench: finish_bench.sh failed"
  for T in stock loop_t2 loop_t3; do gen_complete "$T" && graded_complete "$T" || die "bench: $T incomplete"; done
  log "bench: ALL DONE"
}

# ------------------------------------------------------------------------------------------------------------ results
phase_results() {
  ( cd "$ROOT" && scripts/study/strict_rescore.sh && "$PY" scripts/fill_protocol.py --write && "$PY" scripts/make_results.py && "$PY" scripts/study/launch_kit.py ) || die "results: failed"
  log "results: written to $ROOT/results"
}

# ----------------------------------------------------------------------------------------------------------- publish
# Uploads adapters + results to the Hugging Face repo (scripts/study/publish_hf.sh). Outward-facing, so never part of
# `all`: run it explicitly once RESULTS.md has been checked. DRY_RUN=1 stages and lists without uploading.
phase_publish() {
  [ -f "$ROOT/results/RESULTS.md" ] || die "publish: results/RESULTS.md missing (run the results stage first)"
  for T in 2 3; do arm_complete "$T" || die "publish: loop_t$T is not complete"; done
  ( cd "$ROOT" && bash scripts/study/publish_hf.sh ) || die "publish: failed"
}

# ------------------------------------------------------------------------------------------------------------ status
phase_status() {
  local T a
  echo "distill: $(distill_complete && echo complete || echo "not finished ($(ls "$D"/shard*.jsonl 2>/dev/null | wc -l) shard files)")"
  echo "data:    $(data_complete && echo complete || echo missing) ($D, $A)"
  echo "smoke:   $(smoke_complete && echo complete || echo missing) ($SMOKE_OUT)"
  for T in 2 3; do
    echo "loop_t$T: $(arm_complete "$T" && echo "complete ($(jq1 "$R/loop_t$T/ckpt_best_alesha_v3.json" 'print("ckpt_best step", m.get("step"), {k: round(v, 5) for k, v in (m.get("val") or {}).items()})'))" \
      || echo "$( no_proc "train_fp8_sft.py.*adapter_study/loop_t$T( |$)" && echo missing || echo "running: $(grep -E '"step": [0-9]+' "$L/train_loop_t$T.log" 2>/dev/null | tail -n 1 | cut -c1-120)")")"
  done
  for a in loop_t2 loop_t3; do echo "parity $a: $(parity_complete "$a" && echo complete || echo missing)"; done
  for a in stock loop_t2 loop_t3; do echo "bench $a: generation $(gen_complete "$a" && echo complete || echo incomplete); graded $(graded_complete "$a" && echo complete || echo incomplete)"; done
}

case "${1:-}" in
  distill) phase_distill ;;
  data) phase_data ;;
  smoke) phase_smoke ;;
  train) phase_train ;;
  parity) phase_parity ;;
  bench) phase_bench ;;
  results) phase_results ;;
  publish) phase_publish ;;
  gate)    # gate <2|3>: the train stage's per-arm gate on its own, for an arm that finished before the other
    [[ "${2:-}" == 2 || "${2:-}" == 3 ]] || die "usage: $0 gate <2|3>"
    arm_complete "$2" || die "loop_t$2 is not complete (ckpt_final / ckpt_best missing)"
    arm_gate "$2" || die "loop_t$2: gate failed" ;;
  all)
    exec 9>"$R/.study.lock"; flock -n 9 || die "another run_adapter_study.sh holds $R/.study.lock"
    log "root $ROOT (HEAD $(git -C "$ROOT" rev-parse --short HEAD)); data $D; anchors $A; runs $R; bench $BENCH; parity $P"
    phase_distill; phase_data; phase_smoke; phase_train; phase_parity; phase_bench; phase_results ;;
  status) phase_status ;;
  *) echo "usage: $0 <distill|data|smoke|train|parity|bench|results|publish|all|status|gate <2|3>>  (publish uploads to the Hub and is not part of all)"; exit 2 ;;
esac
