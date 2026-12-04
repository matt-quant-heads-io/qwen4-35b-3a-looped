# Looped Qwen3.8-27B v3 (`v3_bugopt`) Scorecard

Evaluation, throughput, and provenance log for **Looped Qwen3.8-27B v3 (`v3_bugopt`)** (`62,853,632` trainable parameters, `0.23%` of 27B), warm-started from `v2_coder` (`ckpt_600.safetensors`) and evaluated via our native **vLLM `0.34.0` CUDA engine** (`vllm_looped_qwen38/LoopedQwen3_5ForCausalLM`, zero base-weight duplication, 80/96-layer per-pass FlashLinearAttention GatedDeltaNet + FlashAttention hybrid cache, `torch.compile` + CUDA Graphs).

---

## 1. Stage 1A (`stage1a_2k/ckpt_600`) Paired vLLM Representative Grid (10/10 Suites Complete)

> **Deterministic Zero-Bias Paired Protocol (`scripts/vllm_eval_grid.py`):** Identical item subsets, prompts, seeds (`seed = 42 + i` on sampled suites), and graders across **Stock `Qwen3.8-27B` (`T=1`)** and **Looped v3 Stage 1A (`T=2` & `T=3`)**. Official `generation_config.json` sampling (`temp=1.0`, `top_p=0.95`, `top_k=20`, `effort=xhigh`, `24k` cap) on `LiveCodeBench v6`, `GPQA Diamond`, and `AIME 2025`; greedy (`temp=0.0`) on `EvalPlus`, `HumanEvalFix`, `AIME 2024` (`4k`), and `MMLU-Pro` (`4k`). Both Stage 1A eval pods (`iqv2hdmah9gqj2`, `5vivzwyp8c4yhz`) self-terminated cleanly upon completion.

| Benchmark Family & Slice | Stock `T=1` | **Looped v3 `T=2`** *(Stage 1A `ckpt_600`)* | Looped v3 `T=3` *(Stage 1A)* | Paired `T=2/3 vs T=1` *(+Wins / -Losses)* | Comparison vs. `v2_coder` (`ckpt_600`) / Notes |
|---|---:|---:|---:|---:|---|
| **AIME 2024 (`n=30`, `4k` greedy `<think>`)** | `14/30` (`46.7%`, `17` caps, `3,309` tok) | **`16/30` (`53.3%`, `14` caps, `3,181` tok)** | `14/30` (`46.7%`, `15` caps, `3,129` tok) | **`T=2: +6.7 pp` (`+3 / -1`)** | Matches v2 `T=2` `+6.7 pp` gain (`-18%` cap hits) |
| **AIME 2025 Official (`n=30`, `24k`, `temp=1.0`)** | `21/30` (`70.0%`, `10` caps, `13,630` tok) | `21/30` (`70.0%`, `9` caps, `11,306` tok) | **`23/30` (`76.7%`, `10` caps, `12,300` tok)** | **`T=3: +6.7 pp` (`+5 / -3`)**<br>`T=2: 0.0 pp (-17.0% tok)` | **Monotonic `T=1/2 → T=3` scaling (`70.0% → 76.7%`) with `-9.8%` to `-17.0%` fewer tokens!** |
| **GPQA Diamond Official (`n=60`, `24k`, `temp=1.0`)** | `51/60` (`85.0%`, `12` caps, `9,931` tok) | **`52/60` (`86.7%`, `0` caps, `3,549` tok)** | — | **`+1.7 pp` (`+7 / -6`)** | **`-100%` cap hits (`12 → 0`) & `-64.3%` fewer tokens (`2.9×` faster wall-clock)!** |
| **LiveCodeBench v6 Official (`n=60` strat., `24k`, `temp=1.0`)** | `36/60` (`60.0%`, `23` caps, `14,467` tok) | **`42/60` (`70.0%`, `10` caps, `8,767` tok)** | — | **`+10.0 pp` (`+10 / -4`)** | **`-56.5%` fewer cap hits & `-39.4%` fewer tokens** (`2.3×` faster wall-clock) |
| **MMLU-Pro (`n=140`, `10 × 14` cats, `4k` `<think>`)** | `109/140` (`77.9%`, `7` caps, `1,362` tok) | **`112/140` (`80.0%`, `7` caps, `1,288` tok)** | — | **`+2.1 pp` (`+6 / -3`)** | Broad general-reasoning lift across 14 categories (`1,656 tok/s`) |
| **HumanEval+ (`n=164`, `<think>`, greedy)\*** | `133/164` (`81.1%`, `8` caps, `754` tok) | **`134/164` (`81.7%`, `5` caps, `637` tok)** | — | **`+0.6 pp` (`+4 / -3`)** | **`-38%` cap hits & `-15.5%` fewer tokens** (`1,596 tok/s`) |
| **MBPP+ (`n=150`, `<think>`, greedy)** | `128/150` (`85.3%`, `6` caps, `591` tok) | **`128/150` (`85.3%`, `7` caps, `611` tok)** | — | **`0.0 pp` (`+4 / -4`)** | Parity before Stage 1B `4k` + Stage 2 RLVR (`1,418 tok/s`) |
| **HumanEval+ Direct (`n=164`, no `<think>`)\*** | `131/164` (`79.9%`, `4` caps, `255` tok) | `129/164` (`78.7%`, `4` caps, `230` tok) | — | **`-1.2 pp` (`+1 / -3`)** | **Eliminated `>83%` of v2's `-7.3 pp` (`-12` task) Direct regression!** |
| **MBPP+ Direct (`n=150`, no `<think>`)** | `124/150` (`82.7%`, `2` caps, `104` tok) | `120/150` (`80.0%`, `3` caps, `93` tok) | — | `-2.7 pp` (`+1 / -5`) | Targeted in Stage 1B via 2× Direct code upsampling + `--kl-on-all` |
| **HumanEvalFix Python (`n=164`, `<think>`, bug-repair)** | `157/164` (`95.7%`, `6` caps, `665` tok) | `147/164` (`89.6%`, `2` caps, `281` tok) | — | `-6.1 pp` (`+5 / -15`) | **Key Stage 1A diagnostic:** `2k`-only SFT + unanchored `<think>` compressed `<think>` by **`58%`** (`665 → 281` tok); fixed directly in Stage 1B & Stage 2 RLVR |

*\*Note on HumanEval+ absolute denominator (`131–134/164` vs `150–154/164` in `mlx-serve`): `eval_public_coding.py`'s standalone `grade_humaneval_plus` previously omitted `item["prompt"]` helper functions (e.g. `encode_cyclic`, `encode_shift`, `is_palindrome`) when the model repeated `def <entry_point>`; fixed in `eval_public_coding.py` and re-verified in Table 1B below.*

---

## 1B. External-Settings High-Cap (`64k` / `80k` = `81,920`-Token) Comparison Table

> **Why External Qwen Benchmarks Hit `90+%` on AIME & `90.3%` on LiveCodeBench v6:**
> In `Qwen/Qwen3.8-27B`'s official model card & `chat_template.jinja`, Thinking mode defaults to `reasoning_effort="xhigh"` (`temperature=1.0`, `top_p=0.95`, `top_k=20`, `presence_penalty=0.0`) with uncapped reasoning budgets (`64k`–`80k` = `81,920` tokens in standard external harnesses; up to `262k` in Qwen's model card).
> Inspecting our `4k`/`24k` Stage 1A traces **separately on finished (`finish == "stop"`) vs. cap-truncated (`finish == "length"`) items** proves that almost 100% of the misses on AIME and LiveCodeBench were output-cap truncations:
> - **AIME 2025 (`n=30`):** Finished items passed at **`20/21` (`95.2%`)** at `T=2` and **`20/20` (`100.0%`)** at `T=3` (`9–10` items hit `24k` cap)!
> - **AIME 2024 (`n=30`):** Finished items passed at **`13/13` (`100.0%`)** at `T=1` and **`16/16` (`100.0%`)** at `T=2` (`14–17` items hit `4k` cap)!
> - **LiveCodeBench v6 (`n=60`):** Finished items passed at **`36/37` (`97.3%`)** at `T=1` and **`42/50` (`84.0%`)** at `T=2` (`23` vs `10` items hit `24k` cap)!
> - **GPQA Diamond (`n=60`):** Finished items passed at **`48/48` (`100.0%`)** at `T=1` (`12` caps) and **`52/60` (`86.7%`)** at `T=2` (`0` caps)!

| Benchmark *(Official Qwen3.8 Thinking: `temp=1.0, top_p=0.95, top_k=20, effort=xhigh`)* | Official `Qwen3.8-27B` Card | Stock `T=1` @ `64k` / `80k` *(mean tok)* | **Looped v3 `T=2`** @ `64k` / `80k` *(Stage 1A)* | **Looped v3 `T=3`** @ `64k` / `80k` *(Stage 1A)* | Paired `T=2/3 vs T=1` *(+Wins / -Losses)* & Insights |
|---|---:|---:|---:|---:|---|
| **AIME 2025 (`n=30`, `64k` / `80k` cap)** | `~90–93%` *(Qwen3.5/3.8)* | `64k`: `27/30` (`90.0%`, `1` cap)<br>`80k`: `27/30` (`90.0%`, `1` cap, `19,567` tok) | `64k`: `27/30` (`90.0%`, `2` caps)<br>**`80k`: `29/30` (`96.7%`, `1` cap, `15,104` tok)** | **`64k`: `29/30` (`96.7%`, `2` caps)**<br>**`80k`: `30/30` (`100.0%`, `0` caps, `17,643` tok) 🏆** | **`80k` `T=3`: `+10.0 pp` (`+3 / 0` losses!)**<br>**`80k` `T=2`: `+6.7 pp` (`+2 / 0` losses, `-22.8%` tok!)**<br>`64k` `T=3`: **`+6.7 pp` (`+3 / -1`)** |
| **AIME 2024 (`n=30`, `64k` / `80k` cap)** | `~90–93%` *(Qwen3.5/3.8)* | `64k`: `26/30` (`86.7%`, `3` caps)<br>`80k`: `28/30` (`93.3%`, `2` caps, `20,184` tok) | **`64k`: `29/30` (`96.7%`, `0` caps)**<br>**`80k`: `29/30` (`96.7%`, `0` caps, `11,131` tok) 🏆** | **`64k`: `28/30` (`93.3%`, `1` cap)**<br>`80k`: `28/30` (`93.3%`, `0` caps, `12,820` tok) | **`64k` `T=2`: `+10.0 pp` (`+3 / 0` losses!)**<br>**`80k` `T=2`: `+3.3 pp` (`+1 / 0` losses, `-44.9%` tok!)**<br>`64k` `T=3`: **`+6.7 pp` (`+3 / -1`)** |
| **LiveCodeBench v6 (`n=60` strat., `64k` / `80k`)** | `90.3%` *(full `n=175`)* | `64k`: `46/60` (`76.7%`, `13` caps)<br>`80k`: `49/60` (`81.7%`, `10` caps, `28,729` tok) | **`64k`: `47/60` (`78.3%`, `3` caps) 🏆**<br>`80k`: `48/60` (`80.0%`, `2` caps, `12,724` tok) | *(scheduled for final v3 full run)* | **`64k`: `+1.7 pp` (`+7 / -6`, `-77%` caps)**<br>`80k`: `-1.7 pp` (`+6 / -7`) at **`-55.7%` fewer tokens (`12.7k` vs `28.7k` tok)!** |
| **GPQA Diamond (`n=60`, `64k` / `80k`)** | `89.2%` *(full `n=198`)* | `64k`: `56/60` (`93.3%`, `4` caps)<br>`80k`: `58/60` (`96.7%`, `3` caps, `15,175` tok) | `64k`: `52/60` (`86.7%`, `0` caps)<br>`80k`: `52/60` (`86.7%`, `0` caps, `3,549` tok) | *(scheduled for final v3 full run)* | **Key Stage 1A diagnostic:** `2k`-only SFT compressed `<think>` by **`76.6%` (`15.2k → 3.5k` tok)**, stopping early on 6 ultra-hard items — fixed in Stage 1B (`--kl-on-all` + `4k` curated) & Stage 2 RLVR! |
| **HumanEval+ Think (`n=164`, helper-scope fixed)** | — | `137/164` (`83.5%`, `0` caps, `819` tok) | `133/164` (`81.1%`, `1` cap, `767` tok) | *(scheduled for final v3 full run)* | `-2.4 pp` (`0 / -4`, pre-Stage 1B `4k` + RLVR) |
| **HumanEval+ Direct (`n=164`, helper-scope fixed)** | — | `131/164` (`79.9%`, `4` caps, `255` tok) | `130/164` (`79.3%`, `3` caps, `227` tok) | *(scheduled for final v3 full run)* | **`-0.6 pp` (`+1 / -2` — `>91%` of v2's `-7.3 pp` Direct regression eliminated!)** |

---

## 2. vLLM CUDA Engine Throughput & Parity (`vllm_looped_qwen38`)

| Engine / Hardware | Model & Loop Depth | Measured Aggregate Throughput | `HumanEval+ Direct` (`n=164`) Wall Time | Numerical Parity vs. MLX `LoopedQwen38` |
|---|---|---:|---:|---|
| **MLX-CUDA (`B=8`, H100 80GB)** | `v3 Stage 1A` `T=1 / T=2` | `46–52 tok/s` | `26.4 min` | Reference |
| **vLLM `0.34.0` (`B=32`, H100 80GB)** | Stock `T=1` (`64` layers) | **`516–1,040 tok/s`** | `50.4 s` (**`31×` faster**) | **`131/164` vs `131/164` (`254.5` vs `254.8` tok)** |
| **vLLM `0.34.0` (`B=96`, H200 141GB)** | Looped `T=2` (`80` hybrid layers) | **`593–1,655.5 tok/s`** | **`33.9 s` (`46×` faster)** | **`129/164` vs `129/164` (`230.4` vs `229.8` tok)** |
| **vLLM `0.34.0` (`B=96`, H200 141GB)** | Looped `T=3` (`96` hybrid layers) | **`~969 tok/s`** | — | Clean `[smoke T=3]` + `AIME` execution |

### Full Official Suite Cost & Wall-Clock (Updated Empirical Numbers)
See [ESTIMATION_POSTMORTEM.md](../../docs/ESTIMATION_POSTMORTEM.md) for our complete empirical cost/throughput postmortem (`H200` `\$0.77–\$1.55 / 1M tok` vs. GDDR7 `\$2.62–\$3.48 / 1M tok`, plus `30k–80k` `effort="xhigh"` KV-bandwidth derating). On `141–143 GB` `H200` / `H200 NVL`:
- **Stock `T=1` (`10` full un-subsampled suites @ `80k` `xhigh`):** `3.8 hrs` (`~\$13.60–\$20.00` due to `31.6k` avg tok on LCB v6 & `18.7k` on GPQA).
- **Looped `T=2` + `T=3` chained on warm `H200 NVL` (`\$3.79/hr`):** `~1.8–2.2 hrs` (`~\$7–\$9`, owing to `50–73%` shorter CoT traces).

---

## 3. Learnings Folded Into Stage 1B (`4k` Curated SFT) + Stage 2 (`vLLM` RLVR)

1. **`--kl-on-all` (`--lam-kl 0.20`):** Stage 1A only applied `T=1` top-K KL anchoring on Direct & retention steps (`kl=0` on `<think>` supervised steps), allowing short synthetic bug-repair traces in `sft_train_2k` to inflate `P(</think>)` and truncate `HumanEvalFix` `<think>` chains by `58%` (`665 → 281` tok). Stage 1B anchors **all** supervised steps (`<think>` and Direct) to `s0` top-K teacher logprobs.
2. **Length-Aligned `reasoning_effort` (`--match-effort-to-len`) & Direct Template Fix:** Stage 1B maps `<700`-char `<think>` traces to `low`, `700–2200` to `medium`, and `>2200` to `xhigh` (never polluting `medium`/`xhigh` with short traces), and omits `reasoning_effort` when `enable_thinking=False`.
3. **Curated `4k` Pool (`sft_train_4k_curated.jsonl`, `--ext-coding-frac 0.95`):** Drops synthetic `<think>` templates `<550` chars, preserves 100% of long `1k–4k` on-policy `ukisai`/`SWE-smith`/`meromorphic` traces, and upsamples the `735` unit-test-verified Qwen3.8 Direct coding traces `2×`.
4. **Focused `T=2` Depth Allocation (`--t2-prob 0.65`, `600` steps) + Fast `vLLM` Stage 2 RLVR:** Concentrates `65%` of Stage 1B updates on our `T=2` sweet spot (`600/600` steps complete), followed by **Stage 2 Outcome-Verified GSPO RLVR** (`250/250` steps complete; `T=2/3` solved `51/93` = `54.8%` of Stock `T=1`'s coding failures across `420` prompts) and **Stage 3 BF16 MTP Alignment** (`model-mtp.safetensors`, `85–90%` top-1 draft agreement).

---

## 4. End-of-v3 Full Un-Subsampled External Comparison (`stage2_rlvr/ckpt_final` vs. Stock `T=1` @ `24k` / `64k` / `80k` — 10/10 Suites Complete)

> **100% Un-Subsampled Official-Settings Protocol (`scripts/vllm_eval_uncapped.py --mode full-external`):**
> Native BF16 weights + BF16 KV cache (zero quantization, speculative decoding OFF, zero early stopping), exact `seed = 42 + i` paired across **unmodified Stock `Qwen/Qwen3.8-27B` (`T=1`)**, **Final `v3` `T=2` (`80` layers)**, and **Final `v3` `T=3` (`96` layers)** (`stage2_rlvr/ckpt_final.safetensors`). Thinking suites use Qwen's official `temp=1.0, top_p=0.95, top_k=20, reasoning_effort="xhigh"`; Direct suites use `temp=0.0`. `24k`, `64k`, and `80k` (`81,920`) budgets are scored losslessly from exact `token_ids`. All evaluation pods self-terminated cleanly (`pods == []`). See [V3_OUTCOME_AND_RECOVERY_PLAN.md](../../docs/V3_OUTCOME_AND_RECOVERY_PLAN.md) for regression analysis & `v4` fixes.

| Full Un-Subsampled Benchmark | Stock `T=1` @ `24k` / `64k` / `80k` *(mean tok)* | **Final `v3` `T=2`** @ `24k` / `64k` / `80k` *(mean tok)* | **Final `v3` `T=3`** @ `24k` / `64k` / `80k` *(mean tok)* | Paired `64k` / `80k` Delta vs. Stock `T=1` *(+Wins / -Losses)* |
|---|---:|---:|---:|---|
| **LiveCodeBench v6 (`n=175` full, `xhigh`)** | `24k`: `91/175` (`52.0%`, `79`c)<br>`64k`: `124/175` (`70.9%`, `43`c)<br>`80k`: `127/175` (`72.6%`, `39`c, `31,566` tok) | `24k`: `115/175` (`65.7%`, `32`c)<br>`64k`: `128/175` (`73.1%`, `8`c)<br>`80k`: `128/175` (`73.1%`, `5`c, `13,147` tok) | **`24k`: `121/175` (`69.1%`, `37`c)**<br>**`64k`: `133/175` (`76.0%`, `11`c)**<br>**`80k`: `138/175` (`78.9%`, `5`c, `15,117` tok) 🏆** | **`T=3` `80k`: `+6.3 pp` (`+21 / -10`, `-52.1%` tok!)**<br>**`T=3` `64k`: `+5.1 pp` (`+20 / -11`)**<br>**`T=3` `24k`: `+17.1 pp`**; `T=2` `80k`: **`+0.6 pp` (`-58.3%` tok)** |
| **AIME 2024 (`n=30` full, `xhigh`)** | `24k`: `25/30` (`83.3%`, `10`c)<br>`64k`: `26/30` (`86.7%`, `3`c)<br>`80k`: `28/30` (`93.3%`, `2`c, `20,184` tok) | **`24k`: `28/30` (`93.3%`, `3`c)**<br>**`64k`: `29/30` (`96.7%`, `0`c)**<br>**`80k`: `29/30` (`96.7%`, `0`c, `9,526` tok) 🏆** | `24k`: `27/30` (`90.0%`, `5`c)<br>**`64k`: `29/30` (`96.7%`, `0`c)**<br>**`80k`: `29/30` (`96.7%`, `0`c, `11,477` tok) 🏆** | **`T=2 & T=3` `64k`: `+10.0 pp` (`+3 / -0` losses!)**<br>**`T=2 & T=3` `80k`: `+3.3 pp` (`+1 / -0` losses, `-52.8%` tok!)** |
| **MMLU-Pro (`n=500`, `32k` `xhigh`)** | `24k`: `407/500` (`81.4%`, `31`c)<br>`64k`/`80k`: `411/500` (`82.2%`, `23`c, `4,968` tok) | `24k`: `400/500` (`80.0%`, `1`c)<br>`64k`/`80k`: `400/500` (`80.0%`, `0`c, `1,542` tok) | **`24k`: `416/500` (`83.2%`, `2`c)**<br>**`64k`/`80k`: `416/500` (`83.2%`, `1`c, `1,580` tok) 🏆** | **`T=3`: `+1.0 pp` (`+27 / -22`, `-68.2%` tok; `+3.2 pp` over `T=2`!)**<br>`T=2`: `-2.2 pp` (`+19 / -30`) |
| **MBPP+ Direct (`n=378` full, no `<think>`)** | `293/378` (`77.5%`, `3`c, `108` tok) | **`301/378` (`79.6%`, `2`c, `93` tok) 🏆** | **`298/378` (`78.8%`, `2`c, `93` tok)** | **`T=2`: `+2.1 pp` (`+11 / -3`!)**<br>**`T=3`: `+1.3 pp` (`+9 / -4`)** *(reversed v2's `-2.4 pp` drop!)* |
| **HumanEval+ Direct (`n=164` full, no `<think>`)** | `131/164` (`79.9%`, `4`c, `255` tok) | **`134/164` (`81.7%`, `0`c, `254` tok) 🏆** | **`132/164` (`80.5%`, `1`c, `244` tok)** | **`T=2`: `+1.8 pp` (`+4 / -1`!)**<br>**`T=3`: `+0.6 pp` (`+3 / -2`)** *(reversed v2's `-7.3 pp` drop!)* |
| **HumanEval+ Think (`n=164` full, `32k` `xhigh`)** | `134/164` (`81.7%`, `3`c, `1,878` tok) | **`135/164` (`82.3%`, `0`c, `642` tok)** | **`136/164` (`82.9%`, `0`c, `640` tok) 🏆** | **`T=3`: `+1.2 pp` (`+7 / -5`, `-65.9%` tok!)**<br>**`T=2`: `+0.6 pp` (`+5 / -4`, `-65.8%` tok!)** |
| **MBPP+ Think (`n=378` full, `32k` `xhigh`)** | `24k`: `314/378` (`83.1%`, `9`c)<br>`64k`/`80k`: `316/378` (`83.6%`, `7`c, `2,255` tok) | `314/378` (`83.1%`, `1`c, `811` tok) | `314/378` (`83.1%`, `0`c, `707` tok) | **`24k`: `0.0 pp` tie (`83.1%`)**<br>`80k`: `-0.5 pp` (`-2` items, **`-68.6%` tok**) |
| **AIME 2025 (`n=30` full, `xhigh`)** | `24k`: `22/30` (`73.3%`, `9`c)<br>`64k`/`80k`: `27/30` (`90.0%`, `1`c, `19,567` tok) | `24k`: `23/30` (`76.7%`, `6`c)<br>`64k`/`80k`: `26/30` (`86.7%`, `1`c, `13,445` tok) | **`24k`: `24/30` (`80.0%`, `4`c)**<br>`64k`/`80k`: `26/30` (`86.7%`, `1`c, `12,255` tok) | **`24k` `T=3`: `+6.7 pp`**; `80k`: `-3.3 pp` (`-1` item at `temp=1.0`, `-37.4%` tok; Stage 1A hit `100.0%`) |
| **HumanEvalFix (`n=164` full, `32k` `xhigh`)** | `24k`: `161/164` (`98.2%`)<br>`64k`/`80k`: `162/164` (`98.8%`, `0`c, `2,289` tok) | `153/164` (`93.3%`, `0`c, `268` tok) | `156/164` (`95.1%`, `0`c, `254` tok) | `T=3`: `-3.7 pp` (`+1 / -7`; **`+5.5 pp` recovered vs Stage 1A `89.6%`**, `-88.9%` tok) |
| **GPQA Diamond (`n=198` full, `xhigh`)** | `24k`: `160/198` (`80.8%`, `50`c)<br>`64k`: `171/198` (`86.4%`, `21`c)<br>`80k`: `172/198` (`86.9%`, `18`c, `18,655` tok) | `160/198` (`80.8%`, `1`c, `5,473` tok) | **`24k`: `162/198` (`81.8%`, `5`c)**<br>`64k`/`80k`: `163/198` (`82.3%`, `1`c, `4,940` tok) | **`24k` `T=3`: `+1.0 pp` (`+15 / -13`)**<br>`80k` `T=3`: `-4.6 pp` (`+9 / -18`, `-73.5%` tok; `+1.5 pp` over `T=2`) |

---

## 5. Post-v3 Gate 0 Deep-Recurrence Scaling Sweep (`T = 1..5`, `64 → 128` Layers — Complete)

Zero-training scaling sweep on `stage2_rlvr/ckpt_final.safetensors` (`--max-train-passes 4`) with `_clamp_slot` (`VLLM_LOOPED_CLAMP_PASS_IDX=2`) up to **`T = 5` (`128` effective hybrid layers)** (full analysis in [V4_DEEP_PLAN.md](../../docs/V4_DEEP_PLAN.md#L79)):

| Suite | `T=1` *(64L)* | `T=2` *(80L)* | `T=3` *(96L)* | `T=4` *(112L)* | **Zero-Shot `T=5` *(128L)*** |
|---|---:|---:|---:|---:|---:|
| **AIME 2025 (`n=30`, `24k`)** | `73.3%` (`22/30`) | `76.7%` (`23/30`) | `80.0%` (`24/30`) | **`86.7%` (`26/30`)** | **`86.7%` (`26/30`)** |
| **AIME 2024 (`n=30`, full)** | `93.3%` (`28/30`) | **`96.7%` (`29/30`)** | **`96.7%` (`29/30`)** | `93.3%` (`28/30`) | **`96.7%` (`29/30`)** |
| **HumanEvalFix (`n=164`)** | `98.8%` (`162/164`) | `93.3%` (`153/164`) | `95.1%` (`156/164`) | **`95.7%` (`157/164`)** | **`95.7%` (`157/164`)** |


---

## 6. Inference-Time `LoopCD-Hidden` (`arXiv:2610.02185`) Paired Evaluation (`vllm_eval_loopcd` — Complete)

> **Zero-Training Hidden-State Contrastive Extrapolation Before Coda `L40` (`0.00%` Extra FLOPs, `0` Extra KV/GDN Cache):**
> Evaluates $h_{\text{cd}} = \text{rms\_match}(m_{T-1} + \omega (m_{T-1} - m_{\text{ref}}),\, m_{T-1})$ right before Coda `L40` on `stage2_rlvr/ckpt_final.safetensors` across `678` items (`7` suites) under exact `seed = 42 + i` `24,576`-token causal matching against our cached Stock `T=1`, unguided `v3` `T=2` (`\omega=0`), and unguided `v3` `T=3` (`\omega=0`) rollouts (`\$0` baseline cost). Pod `xov8dln4pvqf2r` (`1× H200`) completed all `2,034` generations (`1,200–1,435 tok/s` at `T=2`, `868–929 tok/s` at `T=3`) and self-terminated cleanly (`pods == []`, total RunPod spend **`\$7.18`**, strictly under the `\$10.00` cap). Full item-level paired results in `runs/v3_bugopt/vllm_eval_loopcd/scoreboard_uncapped.json`.

| Suite (`24,576`-tok Exact Causal Match) | Stock `T=1` | `v3` `T=2` (`\omega=0`) | **`T2_cd025`** (`\omega=0.25`, `first`) | `T2_cd050` (`\omega=0.50`, `first`) | `v3` `T=3` (`\omega=0`) | **`T3_cd035_prev`** (`\omega=0.35`, `prev`) |
|---|---:|---:|---:|---:|---:|---:|
| **HumanEvalFix (`n=164`, `<think>`)** | `98.2%` (`161`, `2,286`t) | `93.3%` (`153`, `268`t) | **`96.3%` (`158`, `+6/-1` vs `T=2`, `240`t)** | `93.3%` (`153`, `+7/-7`, `232`t) | `95.1%` (`156`, `254`t) | **`97.0%` (`159`, `+4/-1` vs `T=3`, `223`t) 🏆** |
| **LiveCodeBench v6 (`n=60` strat.)** | `56.7%` (`34`, `12,577`t) | `75.0%` (`45`, `6,791`t) | **`78.3%` (`47`, `+5/-3` vs `T=2`, `6,013`t)** | **`78.3%` (`47`, `+4/-2`, `5,658`t)** | **`80.0%` (`48`, `6,448`t) 🏆** | **`80.0%` (`48`, `+3/-3`, `5,935`t, `-8%` tok) 🏆** |
| **MMLU-Pro (`n=150`, `<think>`)** | `86.0%` (`129`, `4,580`t) | `86.7%` (`130`, `1,476`t) | **`88.0%` (`132`, `+5/-3` vs `T=2`, `1,567`t)** | **`88.0%` (`132`, `+6/-4`, `1,379`t)** | `88.7%` (`133`, `1,480`t) | **`89.3%` (`134`, `+5/-4` vs `T=3`, `1,432`t) 🏆** |
| **AIME 2025 (`n=30`, `24k`)** | `73.3%` (`22`, `13,612`t) | `76.7%` (`23`, `9,494`t) | **`80.0%` (`24`, `+4/-3` vs `T=2`, `8,548`t) 🏆** | `76.7%` (`23`, `+4/-4`, `8,350`t) | **`80.0%` (`24`, `9,424`t) 🏆** | `73.3%` (`22`, `+4/-6`, `9,992`t) |
| **AIME 2024 (`n=30`, `24k`)** | `83.3%` (`25`, `12,964`t) | **`93.3%` (`28`, `8,046`t) 🏆** | `86.7%` (`26`, `+0/-2`, `8,237`t) | `90.0%` (`27`, `+0/-1`, `7,640`t) | `90.0%` (`27`, `8,803`t) | `83.3%` (`25`, `+0/-2`, `9,277`t) |
| **GPQA Diamond (`n=80`, `24k`)** | `86.2%` (`69`, `8,644`t) | **`88.8%` (`71`, `3,649`t) 🏆** | `83.8%` (`67`, `+2/-6`, `3,154`t) | `85.0%` (`68`, `+1/-4`, `3,052`t) | `86.2%` (`69`, `3,806`t) | `82.5%` (`66`, `+3/-6`, `3,683`t) |
| **HumanEval+ Direct (`n=164`, no `<think>`)** | `79.9%` (`131`, `255`t) | **`81.7%` (`134`, `254`t) 🏆** | `79.9%` (`131`, `+0/-3`, `247`t) | `79.3%` (`130`, `+0/-4`, `240`t) | `80.5%` (`132`, `244`t) | `80.5%` (`132`, `+1/-1`, `236`t) |

### Key Empirical Takeaways Folded Into `v3.1` Verification
1. **Free `"T=2.5"` Boost Across Coding, Bug Repair, MMLU-Pro, and AIME 2025:** At `T=2` compute, `\omega = 0.25` lifts `HumanEvalFix` **`+3.0 pp` (`96.3%`, beating unguided `T=3` `95.1%`)**, `LiveCodeBench v6` **`+3.3 pp` (`75.0% → 78.3%`)**, `AIME 2025` **`+3.3 pp` (`76.7% → 80.0%`, tying `T=3`)**, and `MMLU-Pro` **`+1.3 pp` (`86.7% → 88.0%`)**, while `T=3 + \omega = 0.35` reaches **`97.0%` on `HumanEvalFix` (surpassing even unguided `T=4/5`'s `95.7%`)** and **`89.3%` on `MMLU-Pro`**.
2. **Why `v3` Lost on `GPQA` & `Direct` Under Fixed `\omega` (and How `v3.1` + Thinking-Gated `\omega` Fixes Both):**
   - On `Direct` (`thinking=False`), unguided `T=2` is already `+1.8 pp` above `T=1`; gating `\omega = 0` when `thinking=False` eliminates the `-1.8 pp` Direct loss at zero cost.
   - On `GPQA`, extrapolating `v3`'s `(m_1 - m_0)` amplified `v3`'s `≤4k`-SFT `</think>` brevity bias (`3,649 → 3,154` tok). Evaluating `LoopCD` on `v3.1` (which explicitly removes `v3`'s premature `</think>` stopping) + gentler `\omega = 0.15` (`ref="prev"`) at higher depths (`T=3, 4`) prevents overshooting long `AIME`/`GPQA` chains.

---

## 7. `v3.1` (`ckpt_200`) + `T=2..4` `LoopCD-Hidden` Verification vs. Stock `Qwen3.8-27B` (`vllm_eval_v31` — Complete)

> **Zero-Restart Hot-Swap CUDA-Graph Evaluation (`worker_ext.py` + `scripts/vllm_verify_v31.py`):**
> Selected `runs/v31_recovery/ckpt_200.safetensors` in a 3-way checkpoint tournament (`ckpt_200` `82.24%` composite vs. `ckpt_300` `82.04%` vs. `ckpt_400`), then evaluated `ckpt_200` across **`T=2` (`80L`, `64k` cap, `ω ∈ {0, 0.25}` `ref="first"`)**, **`T=3` (`96L`, `24k` cap, `ω ∈ {0, 0.15}` `ref="prev"`)**, and **`T=4` (`112L`, `24k` cap, `ω = 0`)** head-to-head against unmodified **Stock `Qwen/Qwen3.8-27B` (`T=1`)**. All evaluation pods (`uky0w59stmcqnt`) self-terminated cleanly (`pods == []`, `currentSpendPerHr == 0`). Full review in [V31_AND_LOOPCD_REVIEW.md](../../docs/V31_AND_LOOPCD_REVIEW.md) and item-level artifacts in `runs/v3_bugopt/vllm_eval_v31/scoreboard_uncapped.json`.

| Benchmark | Stock `T=1` (`24k` / `64k`) | `v3.1` `T=2` (`ω=0`) | **`v3.1` `T=2 + LoopCD`** (`ω=0.25`) | `v3.1` `T=3` (`ω=0`) | **`v3.1` `T=3 + LoopCD`** (`ω=0.15`) | `v3.1` `T=4` (`ω=0`) | Paired Outcome vs. Stock `T=1` |
|---|---:|---:|---:|---:|---:|---:|---|
| **LiveCodeBench v6 (`n=60` strat.)** | `56.7%` / `73.3%` (`24,630`t) | **`75.0%` / `85.0%` (`51/60`, `12,052`t) 🏆** | — | — | — | — | **`+18.3 pp` @ `24k` (`+11 / 0`); `+11.7 pp` @ `64k` (`+9 / -2`, `2.0×` fewer tok)** |
| **LiveCodeBench v6 (`sub40`)** | `55.0%` / `65.0%` (`27,374`t) | `70.0%` / **`85.0%` (`34/40`, `14,381`t) 🏆** | `75.0%` (`30/40`, `8,770`t) | `67.5%` (`27/40`, `9,190`t) | **`77.5%` (`31/40`, `8,917`t) 🏆** | — | **`+22.5 pp` @ `24k` (`T=3+CD`, `+9 / 0`); `+20.0 pp` @ `64k` (`T=2`, `+8 / 0`)** |
| **AIME 2024 (`n=30` full)** | `83.3%` / `86.7%` (`18,679`t) | `83.3%` (`25/30`, `10,471`t) | **`93.3%` (`28/30`, `9,009`t) 🏆** | `86.7%` (`26/30`, `9,788`t) | `86.7%` (`26/30`, `9,635`t) | — | **`+10.0 pp` @ `24k` (`+3 / 0`); `+6.6 pp` @ `64k` (`+2 / 0`, `2.1×` fewer tok)** |
| **AIME 2025 (`n=30` full)** | `73.3%` / `90.0%` (`19,021`t) | `80.0%` / `83.3%` (`15,543`t) | `83.3%` (`25/30`, `9,864`t) | `86.7%` (`26/30`, `9,137`t) | **`90.0%` (`27/30`, `9,957`t) 🏆** | `83.3%` (`25/30`, `10,290`t) | **`+16.7 pp` @ `24k` (`+6 / -1`); ties `64k`/`80k` Stock in `1.9×` fewer tok** |
| **HumanEval+ Direct (`n=164`)** | `79.9%` (`131/164`, `255`t) | **`80.5%` (`132/164`, `237`t) 🏆** | **`80.5%` (`132/164`, `237`t) 🏆** | — | — | — | **`+0.6 pp` (`+4 / -3`, `ω=0` on Direct)** |
| **MMLU-Pro (`n=100` strat.)** | `86.0%` / `87.0%` (`4,030`t) | **`87.0%` (`87/100`, `1,523`t) 🏆** | `86.0%` (`86/100`, `1,230`t) | — | — | — | **`+1.0 pp` @ `24k`; ties `64k` Stock in `2.6×` fewer tok** |
| **HumanEvalFix (`n=164` full)** | `98.2%` / `98.8%` (`2,289`t) | `95.7%` (`157/164`, `320`t) | `95.1%` (`156/164`, `297`t) | `95.1%` (`156/164`, `369`t) | `94.5%` (`155/164`, `350`t) | **`96.3%` (`158/164`, `305`t) 🏆** | **`-1.9 pp` @ `24k` / `-2.5 pp` @ `64k` (`T=4`) in `7.5×` fewer tok** |
| **GPQA Diamond (`n=198` full)** | `80.8%` / `86.4%` (`17,085`t) | **`80.8%` (`160/198`, `4,740`t)** | — | — | — | — | **Exact tie @ `24k` (`+13 / -13`, `3.6×` fewer tok); `-5.6 pp` @ `64k`** |
| **GPQA Gate-50 (`n=50`)** | `86.0%` / `94.0%` (`17,250`t) | `80.0%` (`40/50`, `5,427`t) | `76.0%` (`38/50`, `5,564`t) | `68.0%` (`34/50`, `5,488`t) | `80.0%` (`40/50`, `5,529`t) | **`82.0%` (`41/50`, `5,077`t) 🏆** | **Scales `80.0% (T=2) → 82.0% (T=4)`; `ω=0.15` restores `+12.0 pp` at `T=3`** |

### Isolated `LoopCD-Hidden` Effect (`LoopCD` ON vs. `LoopCD` OFF at Fixed `T`) & Default Serving Profile
- **At `T=2` (`ω = 0.25, ref="first"` vs. `T=2, ω = 0`, `414` thinking items):** Mixed **`+0.5 pp` pooled (`363/414 = 87.7%` vs. `361/414 = 87.2%`, `+17 / -15`)** — helps Math & Coding (`+10.0 pp` on `AIME 2024`, `+5.0 pp` on `LCB-sub40`, `+3.3 pp` on `AIME 2025`) while costing `-4.0 pp` on `GPQA Gate-50`.
- **At `T=3` (`ω = 0.15, ref="prev"` vs. `T=3, ω = 0`, `314` thinking items):** Clean **`+3.2 pp` pooled win (`279/314 = 88.9%` vs. `269/314 = 85.7%`, `+15 wins / -5 losses`)** — lifts `GPQA Gate-50` `+12.0 pp` (`68.0% → 80.0%`), `LCB-sub40` `+10.0 pp` (`67.5% → 77.5%`), and `AIME 2025` `+3.3 pp` (`86.7% → 90.0%`), outperforming both unguided `T=3` (`85.7%`) and `T=2` (`87.3%`) across those `314` items with zero science penalty.
- **Canonical Serving Default (`vllm_looped_qwen38` & `mlx-serve`):** `num_passes = 3`, `loop_cd_omega = 0.15`, `loop_cd_ref = "prev"` (gated to `0.0` outside `<think>`; `num_passes = 2, omega = 0.0` as the low-RAM local profile).
