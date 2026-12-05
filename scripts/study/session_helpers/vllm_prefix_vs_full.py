"""Serving-side differential: through the benchmark engine (stock topology, prefix caching off), score the full
sequence, the prefix alone, the suffix-perturbed sequence and the full sequence again; compare the log-probs of the
prefix tokens. A causal engine changes nothing but kernel noise. Run from main with /opt/vllm/bin/python."""
import json
import random
import sys


def main() -> None:
    sys.path.insert(0, "bench")
    from common import DEFAULT_MODEL, ArmSpec, build_engine
    from vllm import SamplingParams
    from vllm.inputs import TokensPrompt

    items = json.load(open("/dev/shm/bench/parity/torch_ref.json"))["items"]
    it = items[int(sys.argv[1]) if len(sys.argv) > 1 else 0]
    ids, plen = list(it["ids"]), int(it["prompt_len"])
    L = len(ids)
    j = plen + (L - plen) // 2
    rng = random.Random(7)
    pert = ids[:]
    for t in range(j + 1, L):
        pert[t] = rng.randrange(1000, 100000)
    one = ids[:]
    one[j + 1] = rng.randrange(1000, 100000)
    llm, _tok = build_engine(DEFAULT_MODEL, [ArmSpec.parse("stock|stock|1|none")], max_model_len=max(4096, L + 16), max_num_seqs=8, gpu_mem=0.9)
    sp = SamplingParams(max_tokens=1, prompt_logprobs=0, temperature=0.0, skip_special_tokens=False)
    names = ["full", "prefix_only", "perturbed_suffix", "single_token_j+1", "full_again"]
    prompts = [ids, ids[: j + 1], pert, one, ids]
    outs = llm.generate([TokensPrompt(prompt_token_ids=p) for p in prompts], sp)

    def lps(o, n):
        return [float(o.prompt_logprobs[t][ids[t]].logprob) for t in range(1, n + 1)]  # tokens 1..n (given < t)

    ref = lps(outs[0], j)
    print(f"item: L={L} prompt_len={plen} split j={j}; prefix tokens compared: {len(ref)}", flush=True)
    for name, o in zip(names[1:], outs[1:]):
        cur = lps(o, j)
        d = [abs(a - b) for a, b in zip(ref, cur)]
        changed = [t for t, x in enumerate(d) if x > 1e-6]
        mx = max(d)
        print(f"[vLLM {name} vs full] prefix log-prob changes: n={len(changed)} of {len(d)}, max {mx:.4g} at token {d.index(mx) + 1}, "
              f"mean abs {sum(d) / len(d):.3g}; positions first {changed[:6]} last {changed[-6:]}", flush=True)
    # scored separately (different batch composition than the 5-prompt batch)
    o_alone = llm.generate([TokensPrompt(prompt_token_ids=ids)], sp)[0]
    cur = lps(o_alone, j)
    d = [abs(a - b) for a, b in zip(ref, cur)]
    print(f"[vLLM full scored alone vs in the batch] n={sum(1 for x in d if x > 1e-6)} of {len(d)}, max {max(d):.4g}, mean abs {sum(d) / len(d):.3g}", flush=True)
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
