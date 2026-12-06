#!/usr/bin/env python3
"""The strict scoring rule behind the published headline table (results/RESULTS.md "Headline table"; the Hub model card).

Under this study's own protocol a reasoning completion may run to 65,536 new tokens on LiveCodeBench and AIME (32,768 on
HumanEvalFix), and AIME's final answer is read by an LLM grader.  The strict rule re-scores the very same per-item records
with a fixed thinking budget and no credit for an answer that was cut off: an item counts only if the suite's own grader
accepted the completion (execution for the code suites, the regex reader for AIME), the completion stopped by itself
(`finish == "stop"`) and it used at most THINK_CAP new tokens.  LiveCodeBench v6 is additionally reported on two fixed
subsets of its 175 problems: a seeded stratified draw of 60 (`random.Random(42)` over the difficulty buckets in sorted
order, round(60 * bucket / 175) from each: 15 easy / 18 medium / 27 hard) and the vendored evaluation harness's fixed list
of 33 hard problems (`DSV41_ALL33_IDS` in third_party/loopedqwen/scripts/vllm_eval_v4_six_arm.py; 8 medium / 25 hard by the
dataset's own rating).  scripts/study/rescore_strict.py applies the rule after the fact; nothing is regenerated, so the
sampling, the precision, the prompts and the adapters are this study's in every cell.
"""
THINK_CAP = 32768            # new tokens a completion may use under the strict rule (LiveCodeBench, AIME, HumanEvalFix alike): the model's
                             # maximum output length (author's order of 2026-12-06; the budget was 28,672 from the rule's introduction until then)
LCB_STRATIFIED_N = 60        # the seeded stratified LiveCodeBench v6 subset
LCB_HARD_N = 33              # the vendored harness's fixed hard list
