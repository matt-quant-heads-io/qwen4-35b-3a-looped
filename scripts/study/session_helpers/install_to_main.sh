#!/bin/bash
# Install the retargeted files from the worktree into the main checkout's working tree without disturbing
# running processes: copy to a temp name next to the target and mv over it (new inode; a running bash script
# or python module keeps its old inode), then remove the superseded module files. Byte identity is verified.
set -uo pipefail
WT=/workspace/qwen4-35b-3a-looped/.claude/worktrees/sharp-goldberg-27fd28
MAIN=/workspace/qwen4-35b-3a-looped
NEW=(scripts/openrouter_client.py scripts/distill_teacher_traces.py scripts/llm_rlvr_judge.py scripts/openrouter_effort_probe.py
     scripts/run_adapter_study.sh bench/llm_answer_grade.py results/PROTOCOL_adapter_study.md
     .gitignore bench/gpqa_diamond.py bench/healthbench_pro.py bench/run_arm_sweep.sh scripts/make_results.py scripts/run_v3_recipe.sh
     third_party/loopedqwen/scripts/train_v3_rlvr.py)
OLD=(scripts/kimi_client.py scripts/distill_kimi_traces.py scripts/kimi_rlvr_judge.py scripts/kimi_effort_probe.py
     scripts/run_kimi_study.sh bench/kimi_answer_grade.py results/PROTOCOL_kimi_study.md)
rc=0
for f in "${NEW[@]}"; do
  [[ -f "$WT/$f" ]] || { echo "MISSING in worktree: $f"; rc=1; continue; }
  mkdir -p "$(dirname "$MAIN/$f")"
  cp -p "$WT/$f" "$MAIN/$f.__new" && mv -f "$MAIN/$f.__new" "$MAIN/$f" || { echo "install FAILED: $f"; rc=1; continue; }
  if cmp -s "$WT/$f" "$MAIN/$f"; then echo "installed $f (mode $(stat -c %a "$MAIN/$f"))"; else echo "MISMATCH after install: $f"; rc=1; fi
done
for f in "${OLD[@]}"; do
  if [[ -e "$MAIN/$f" ]]; then rm -f "$MAIN/$f" && echo "removed $f"; else echo "already absent: $f"; fi
done
rm -f "$MAIN"/scripts/__pycache__/kimi_*.pyc "$MAIN"/bench/__pycache__/kimi_*.pyc "$MAIN"/scripts/__pycache__/distill_kimi_*.pyc 2>/dev/null
echo "== main git status (tracked changes + new files) =="
cd "$MAIN" && git status --short | grep -v -E '^\?\? (\.claude/|results/_obsolete_qwen4_teacher/|resume_from_here\.md|results/adapters)'
echo "== leftover kimi references in main (excluding the protocol's provenance note, untracked notes and obsolete dirs) =="
grep -rIl -i -E 'kimi|moonshot' --exclude-dir=.git --exclude-dir=.claude --exclude-dir=_obsolete_qwen4_teacher --exclude-dir=__pycache__ . | grep -v -E '^./(results/PROTOCOL_adapter_study.md|resume_from_here.md)$' || echo "(none)"
exit $rc
