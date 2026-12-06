#!/bin/bash
# scripts/study/arm_specs.sh -- the arm specs of the study by tag (bench/common.py grammar), shared by the Modal launchers
# (scripts/study/terminal_bench_wave.sh, scripts/study/modal_chain.sh).  Source it from the main checkout; `spec <tag>` then
# prints the spec "<tag>|<mode>|<passes>|<ckpt>[|key=value,...]" or fails on an unknown tag.
#
#   stock, stock_fp8, loop_t2, loop_t3, loopcd_t2, loopcd_t3, loop_t2_fp8, loop_t3_fp8, loopcd_t2_fp8, loopcd_t3_fp8, glm_t2, glm_t2_fp8
RUNS="${RUNS:-/dev/shm/runs/adapter_study}"
T2="${RUNS}/loop_t2/ckpt_best_alesha_v3.safetensors"; T3="${RUNS}/loop_t3/ckpt_best_alesha_v3.safetensors"; G2="${RUNS}/glm_t2/ckpt_best_alesha_v3.safetensors"
spec() {
  case "$1" in
    stock) echo "stock|stock|1|none" ;;                        stock_fp8) echo "stock_fp8|stock|1|none|base=fp8" ;;
    loop_t2) echo "loop_t2|looped|2|${T2}" ;;                  loop_t2_fp8) echo "loop_t2_fp8|looped|2|${T2}|base=fp8" ;;
    loop_t3) echo "loop_t3|looped|3|${T3}" ;;                  loop_t3_fp8) echo "loop_t3_fp8|looped|3|${T3}|base=fp8" ;;
    loopcd_t2) echo "loopcd_t2|looped|2|${T2}|cd_omega=0.20,cd_ref=first" ;;
    loopcd_t2_fp8) echo "loopcd_t2_fp8|looped|2|${T2}|cd_omega=0.20,cd_ref=first,base=fp8" ;;
    loopcd_t3) echo "loopcd_t3|looped|3|${T3}|cd_omega=0.15,cd_ref=first" ;;
    loopcd_t3_fp8) echo "loopcd_t3_fp8|looped|3|${T3}|cd_omega=0.15,cd_ref=first,base=fp8" ;;
    glm_t2) echo "glm_t2|looped|2|${G2}" ;;                    glm_t2_fp8) echo "glm_t2_fp8|looped|2|${G2}|base=fp8" ;;
    *) echo "unknown tag $1" >&2; return 1 ;;
  esac
}
