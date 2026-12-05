#!/usr/bin/env python3
"""CPU checks of the Rapid-MLX ablation switches (no model, no GPU):

    /opt/vllm/bin/python tests/test_ablation_cpu.py

Checks: the arm-spec grammar of bench/common.py (parse_arm_options / ArmSpec: the new keys, their validation, the dense
budget resolution, the topology string, backward compatibility of the LoopCD field); the vendored plugin's
`qwen4_ablation` module on stand-in classes (the PLE identity wrapper returns the unmodified input and leaves the input
alone even when the wrapped layer mutates it, idempotent installation, the indexer budget check raises on a mismatch
and refuses a second expectation); install_from_env is a no-op without the variables; and bench/decode_profile.py's
kernel-name attribution and trace parsing on a synthetic Kineto trace.  Run from any directory."""
import gzip
import json
import math
import os
import sys
import tempfile
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "bench"))
sys.path.insert(0, str(ROOT / "third_party/loopedqwen/vllm_looped_qwen38"))
from common import ArmSpec, parse_arm_options, parse_arms, parse_loopcd_field  # noqa: E402
from vllm_looped_qwen38 import qwen4_ablation as abl  # noqa: E402
import decode_profile as dp  # noqa: E402

# 1. grammar
a = ArmSpec.parse("stock|stock|1|none")
assert a.ple == "on" and a.qsa_budget == "" and not a.ablated and a.topology == "stock" and a.qsa_budget_for(40960) is None
b = ArmSpec.parse("abl_nople|stock|1|none|ple=off")
assert b.ple == "off" and b.ablated and b.topology == "stock[ple=off]" and b.ablation_desc == "PLE n-gram contribution knocked out"
c = ArmSpec.parse("abl_denseqsa|stock|1|none|qsa_budget=dense")
assert c.qsa_budget == "dense" and c.qsa_budget_for(69632) == 69632 and c.qsa_budget_for(40962) == 40964 and c.qsa_budget_for(24576) == 24576
assert c.topology == "stock[qsa_budget=dense]"
d = ArmSpec.parse("x|stock|1|none|qsa_budget=8192,ple=off")
assert d.qsa_budget == "8192" and d.qsa_budget_for(65536) == 8192 and d.topology == "stock[ple=off,qsa_budget=8192]"
assert parse_arm_options("cd_omega=0.15,cd_ref=first") == {"cd_omega": 0.15, "cd_ref": "first"}
assert parse_loopcd_field("cd_omega=0.20,cd_ref=prev") == (0.2, "prev")
for bad in ("ple=on", "ple=0", "ple=", "qsa_budget=2047", "qsa_budget=0", "qsa_budget=-4", "qsa_budget=sparse", "cd_omega=0.2", "cd_ref=first",
            "foo=1", "ple=off,ple=off", "cd_omega=0,cd_ref=first", "cd_omega=nan,cd_ref=first", "cd_omega=0.2,cd_ref=last", "ple", ""):
    try:
        parse_arm_options(bad)
        raise SystemExit(f"accepted {bad!r}")
    except ValueError:
        pass
try:
    parse_loopcd_field("cd_omega=0.2,cd_ref=first,ple=off")
    raise SystemExit("parse_loopcd_field accepted an ablation key")
except ValueError:
    pass
try:
    ArmSpec.parse("x|stock|1|none|cd_omega=0.2,cd_ref=first")
    raise SystemExit("LoopCD on a stock arm accepted")
except ValueError:
    pass
try:
    parse_arms(["stock|stock|1|none", "abl_nople|stock|1|none|ple=off"])
    raise SystemExit("two topologies in one engine accepted")
except ValueError:
    pass
assert parse_arms(["abl_nople|stock|1|none|ple=off"])[0].topology == "stock[ple=off]"
print("grammar OK")

# 2. the plugin module on stand-in classes
assert abl.install_from_env({}) == {}
assert abl.qsa_budget_expected({}) is None and abl.qsa_budget_expected({"VLLM_QWEN4_QSA_BUDGET": " 69632 "}) == 69632
assert abl.ablate_ple_requested({"VLLM_QWEN4_ABLATE_PLE": "1"}) and not abl.ablate_ple_requested({"VLLM_QWEN4_ABLATE_PLE": "0"}) and not abl.ablate_ple_requested({})
for bad in ("0", "-1", "x", "2048.0"):
    try:
        abl.qsa_budget_expected({"VLLM_QWEN4_QSA_BUDGET": bad})
        raise SystemExit(f"accepted budget {bad!r}")
    except ValueError:
        pass


class FakePLE:
    calls = 0

    def forward(self, hidden_states, input_ids, query_start_loc, ngram_context):
        FakePLE.calls += 1
        out = hidden_states + 1.0          # the real layer returns stream + PLE(x) in a new tensor
        hidden_states.mul_(0.0)            # worst case: a layer that also scribbles on its input
        return out


h = torch.arange(6.0).reshape(2, 3)
assert not abl.ple_ablation_installed(FakePLE)
assert abl.install_ple_ablation(FakePLE) and not abl.install_ple_ablation(FakePLE) and abl.ple_ablation_installed(FakePLE)
out = FakePLE().forward(h, None, None, None)
assert torch.equal(out, torch.arange(6.0).reshape(2, 3)) and FakePLE.calls == 1, out   # identity of the input as it came in; the layer did run
assert FakePLE.forward.__wrapped__ is not None and FakePLE.forward._qwen4_ablation == abl.PLE_PATCH_MARK


class FakeIndexer:
    def __init__(self, *, budget, ratio=4):
        self.token_topk = budget
        self.compress_ratio = ratio
        self.layer_id = 3


assert abl.install_qsa_budget_check(FakeIndexer, 69632) and not abl.install_qsa_budget_check(FakeIndexer, 69632)
FakeIndexer(budget=69632)
FakeIndexer(budget=69632)
try:
    FakeIndexer(budget=2048)
    raise SystemExit("a mismatching indexer budget was accepted")
except RuntimeError:
    pass
try:
    abl.install_qsa_budget_check(FakeIndexer, 2048)
    raise SystemExit("a second expectation was accepted")
except RuntimeError:
    pass

# the worker read-backs (inspect_model / tensor_inventory) on nn.Module stand-ins named like the real classes
import torch.nn as nn  # noqa: E402

Qwen4ExpPLELayer = type("Qwen4ExpPLELayer", (nn.Module,), {"forward": lambda self, h, i, q, n: h + 1.0})


class QSAIndexer(nn.Module):
    def __init__(self, budget):
        super().__init__()
        self.token_topk, self.compress_ratio, self.block_topk = budget, 4, budget // 4


class Tiny(nn.Module):
    def __init__(self):
        super().__init__()
        self.ple, self.idx0, self.idx1 = Qwen4ExpPLELayer(), QSAIndexer(8192), QSAIndexer(8192)
        self.w = nn.Parameter(torch.zeros(4, 4))
        self.register_buffer("hc_norm", torch.ones(3))


st = abl.inspect_model(Tiny())
assert st == {"ple_layers": 1, "ple_patched": [False], "indexers": 2, "indexer_budgets": [8192], "indexer_block_topk": [2048]}, st
assert abl.install_ple_ablation(Qwen4ExpPLELayer) and abl.inspect_model(Tiny())["ple_patched"] == [True]
assert torch.equal(Tiny().ple(torch.zeros(2), None, None, None), torch.zeros(2))   # patched: identity of the input
inv = abl.tensor_inventory(Tiny())
assert sorted(r[0] for r in inv["tensors"]) == ["hc_norm", "w"] and all(r[1] == "cpu" for r in inv["tensors"]), inv
assert sum(r[2] for r in inv["tensors"]) == 16 * 4 + 3 * 4, inv
summ = dp.summarize_inventory({"tensors": inv["tensors"], "allocated_gib": 1.5})
assert summ["allocated_gib"] == 1.5 and summ["model_tensors_cuda_gib"] == 0.0 and summ["model_tensors_host_gib"] == round(76 / 2**30, 3), summ
assert summ["model_tensors_by_component"]["hyper_connections"]["tensors"] == 1 and summ["model_tensors_by_component"]["other"]["tensors"] == 1, summ
q = ArmSpec.parse("abl_qsa8k|stock|1|none|qsa_budget=8192")
assert q.qsa_budget_for(69632) == 8192 and q.topology == "stock[qsa_budget=8192]" and "8192" in q.ablation_desc, q
print("plugin module OK")

# 3. decode profile: attribution + trace parsing
assert dp.categorize("_hc_up_gate_mix_triton_kernel", dp.KERNEL_CATEGORIES) == "hyper_connections"
assert dp.categorize("Qwen4Exp HC down+SiLU GEMM", dp.KERNEL_CATEGORIES) == "hyper_connections"
assert dp.categorize("_grouped_gemma_rmsnorm_kernel", dp.KERNEL_CATEGORIES) == "hyper_connections"
assert dp.categorize("_ple_gate_kernel", dp.KERNEL_CATEGORIES) == "ple_ngram"
assert dp.categorize("_lookup_ple_embedding_from_pinned_kernel", dp.KERNEL_CATEGORIES) == "ple_ngram"
assert dp.categorize("_qsa_mqa_paged_uniform_kernel", dp.KERNEL_CATEGORIES) == "qsa_indexer_topk"
assert dp.categorize("void persistent_topk_kernel<...>", dp.KERNEL_CATEGORIES) == "qsa_indexer_topk"
assert dp.categorize("_qsa_merge_splitk_kernel", dp.KERNEL_CATEGORIES) == "qsa_attention"
assert dp.categorize("fused_recurrent_gated_delta_rule_fwd_kernel", dp.KERNEL_CATEGORIES) == "linear_attention_gdn"
assert dp.categorize("causal_conv1d_update_kernel", dp.KERNEL_CATEGORIES) == "linear_attention_gdn"
assert dp.categorize("fused_moe_kernel", dp.KERNEL_CATEGORIES) == "moe"
assert dp.categorize("void vllm::moe::topk_softmax", dp.KERNEL_CATEGORIES) == "moe"
assert dp.categorize("silu_and_mul_kernel", dp.KERNEL_CATEGORIES) == "moe"
assert dp.categorize("void vllm::rms_norm_kernel<c10::BFloat16>", dp.KERNEL_CATEGORIES) == "norms"
assert dp.categorize("nvjet_tst_128x64_64x8_1x1_v_bz_TNT", dp.KERNEL_CATEGORIES) == "dense_gemm"
assert dp.categorize("sm100_xmma_gemm_bf16bf16_bf16f32_f32_tn_n_tilesize128x256x64", dp.KERNEL_CATEGORIES) == "dense_gemm"
assert dp.categorize("void at::native::vectorized_elementwise_kernel<...>", dp.KERNEL_CATEGORIES) == "other"
assert dp.categorize("[gpu_memcpy] Memcpy DtoD", dp.KERNEL_CATEGORIES) == "copies_memops"
assert dp.categorize("model.language_model.layers.1.ple.ple_embedding.weight", dp.PARAM_CATEGORIES) == "ple_ngram"
assert dp.categorize("model.language_model.layers.5.attn_hyper_connection.input_mix_weight_down.weight", dp.PARAM_CATEGORIES) == "hyper_connections"
assert dp.categorize("model.language_model.layers.5.mlp.experts.w13_weight", dp.PARAM_CATEGORIES) == "moe_experts"
assert dp.categorize("model.language_model.layers.3.self_attn.indexer.index_qk_proj.weight", dp.PARAM_CATEGORIES) == "qsa_attention"
assert dp.categorize("model.language_model.layers.0.linear_attn.in_proj_qkvz.weight", dp.PARAM_CATEGORIES) == "linear_attention_gdn"
assert dp.categorize("loop_adapters.mixer.3.weight", dp.PARAM_CATEGORIES) == "loop_adapter"
with tempfile.TemporaryDirectory() as td:
    ev = [{"ph": "X", "cat": "kernel", "name": "_hc_up_gate_mix_triton_kernel", "ts": 100.0, "dur": 30.0},
          {"ph": "X", "cat": "kernel", "name": "fused_moe_kernel", "ts": 140.0, "dur": 50.0},
          {"ph": "X", "cat": "kernel", "name": "fused_moe_kernel", "ts": 200.0, "dur": 10.0},
          {"ph": "X", "cat": "gpu_memcpy", "name": "Memcpy DtoD", "ts": 215.0, "dur": 5.0},
          {"ph": "X", "cat": "cpu_op", "name": "aten::mm", "ts": 90.0, "dur": 1000.0},
          {"ph": "i", "cat": "kernel", "name": "ignored", "ts": 0.0}]
    p = Path(td) / "w.pt.trace.json.gz"
    with gzip.open(p, "wt") as fh:
        json.dump({"traceEvents": ev}, fh)
    us, cnt, span, total = dp.parse_traces([p])
    assert us == {"_hc_up_gate_mix_triton_kernel": 30.0, "fused_moe_kernel": 60.0, "[gpu_memcpy] Memcpy DtoD": 5.0}, us
    assert cnt["fused_moe_kernel"] == 2 and math.isclose(span, 120.0) and math.isclose(total, 95.0), (cnt, span, total)
    att = dp.attribute(us, cnt)
    assert att["by_category_pct"]["moe"] == round(100 * 60 / 95, 2) and att["by_category_pct"]["hyper_connections"] == round(100 * 30 / 95, 2)
    assert att["by_category_pct"]["copies_memops"] == round(100 * 5 / 95, 2) and att["top_kernels"][0]["name"] == "fused_moe_kernel"
    assert att["other_top"] == []
print("decode profile attribution OK")
print("ALL CPU CHECKS PASSED")
