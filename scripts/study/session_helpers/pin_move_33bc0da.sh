#!/bin/bash
# Move the vendored third_party/loopedqwen tree from upstream c9a1f1c to 33bc0da inside the WORKTREE,
# keeping our local patch commits: files changed only upstream are copied; files changed on both sides
# are 3-way merged (git merge-file: ours / base=c9a1f1c / theirs=33bc0da). Nothing is staged or committed here.
set -uo pipefail
WT=/workspace/qwen4-35b-3a-looped/.claude/worktrees/sharp-goldberg-27fd28
UP=/tmp/claude-0/-workspace-qwen4-35b-3a-looped--claude-worktrees-sharp-goldberg-27fd28/d15cc302-a230-4a15-8780-27477815cbf5/scratchpad/upstream_probe/loopedqwen
OLD=c9a1f1c5fc6b196d554186c6d0b84cdfd6157d56; NEW=33bc0dacf2509f761767db10661c7701b78a5907
[[ "$(git -C "$UP" rev-parse HEAD)" == "$NEW" ]] || { echo "upstream clone is not at $NEW"; exit 2; }
LOCAL_PATCHED=" vllm_looped_qwen38/vllm_looped_qwen38/__init__.py vllm_looped_qwen38/vllm_looped_qwen38/modeling_looped_qwen4_exp.py "
T=$(mktemp -d); conflicts=0; copied=0; merged=0
while read -r st path; do
  dst="$WT/third_party/loopedqwen/$path"
  case "$st" in
    A|M)
      if [[ "$LOCAL_PATCHED" == *" $path "* ]]; then
        git -C "$UP" show "$OLD:$path" > "$T/base"; git -C "$UP" show "$NEW:$path" > "$T/theirs"; cp "$dst" "$T/ours"
        git merge-file -p -L ours -L base -L theirs "$T/ours" "$T/base" "$T/theirs" > "$T/merged"; rc=$?
        if (( rc < 0 )); then echo "merge error on $path"; exit 3; fi
        (( rc > 0 )) && { echo "CONFLICTS ($rc) in $path"; conflicts=$((conflicts+rc)); }
        cp "$T/merged" "$dst"; merged=$((merged+1)); echo "merged  $path (conflict hunks: $rc)"
      else
        mkdir -p "$(dirname "$dst")"; cp -p "$UP/$path" "$dst"; copied=$((copied+1))
      fi ;;
    D) echo "upstream DELETED $path (not expected)"; exit 4 ;;
    *) echo "unhandled status $st $path"; exit 5 ;;
  esac
done < <(git -C "$UP" diff --name-status "$OLD" "$NEW")
echo "copied $copied files, merged $merged files, conflict hunks $conflicts"
echo "== remaining differences vs upstream $NEW (expected: our patched files, UPSTREAM.md, .gitignore rename) =="
diff -rq --exclude=.git --exclude=__pycache__ --exclude=build --exclude='*.egg-info' --exclude=data "$UP" "$WT/third_party/loopedqwen" | sed "s#$UP#UP#; s#$WT/third_party/loopedqwen#WT#" | sort
rm -rf "$T"
