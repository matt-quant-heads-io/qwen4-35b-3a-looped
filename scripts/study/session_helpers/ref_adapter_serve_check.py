"""Serve the released 4-mixer adapter through bench/common.py's engine builder at T=3 and greedy-answer two prompts.
Run from the MAIN checkout: CUDA_VISIBLE_DEVICES=<g> /opt/vllm/bin/python -u <this file> <ckpt>."""
import json
import sys


def main() -> None:
    sys.path.insert(0, "bench")
    from common import DEFAULT_MODEL, ArmSpec, activate_arm, build_engine, chat_prompt, generate

    ckpt = sys.argv[1]
    arms = [ArmSpec.parse(f"ref_t3|looped|3|{ckpt}")]
    llm, tok = build_engine(DEFAULT_MODEL, arms, max_model_len=4096, max_num_seqs=4, gpu_mem=0.85)
    activate_arm(llm, arms[0])
    qs = ["What is 17 * 23? Answer with the number only.", "Name the capital of Australia in one word."]
    objs, lens = zip(*[chat_prompt(tok, [{"role": "user", "content": q}], thinking=False, effort=None) for q in qs])
    rows = generate(llm, tok, list(objs), list(lens), thinking=False, max_tokens=64, max_model_len=4096, greedy=True)
    for q, r in zip(qs, rows):
        print("[serve-check] Q:", q, "| A:", json.dumps(r["text"][:120]), "| tokens", r["tokens"], "| finish", r["finish"], flush=True)
    print("[serve-check] DONE", flush=True)


if __name__ == "__main__":
    main()
