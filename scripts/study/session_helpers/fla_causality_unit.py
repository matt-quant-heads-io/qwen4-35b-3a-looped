"""Unit test: is fla's chunk_gated_delta_rule causal on this GPU / triton? Perturb the suffix after position j of random
inputs and measure the change of the outputs at positions <= j, for the fla kernel and the transformers torch reference."""
import torch

from fla.ops.gated_delta_rule import chunk_gated_delta_rule
from transformers.models.qwen4_exp.modeling_qwen4_exp import torch_chunk_gated_delta_rule

torch.manual_seed(0)
dev = torch.device("cuda")
B, S, H, Dk, Dv = 1, 1024, 16, 128, 128
for j in (100, 511, 512, 700):
    q = torch.randn(B, S, H, Dk, device=dev, dtype=torch.bfloat16)
    k = torch.randn(B, S, H, Dk, device=dev, dtype=torch.bfloat16)
    v = torch.randn(B, S, H, Dv, device=dev, dtype=torch.bfloat16)
    g = -torch.rand(B, S, H, device=dev, dtype=torch.float32) * 0.1
    beta = torch.rand(B, S, H, device=dev, dtype=torch.bfloat16)
    qn = (q.float() * torch.rsqrt((q.float() ** 2).sum(-1, keepdim=True) + 1e-6)).to(q.dtype)
    kn = (k.float() * torch.rsqrt((k.float() ** 2).sum(-1, keepdim=True) + 1e-6)).to(k.dtype)
    def pert(x):
        y = x.clone(); y[:, j + 1 :] = torch.randn_like(y[:, j + 1 :]); return y
    q2, k2, v2 = pert(qn), pert(kn), pert(v)
    g2, b2 = g.clone(), beta.clone(); g2[:, j + 1 :] = -torch.rand_like(g2[:, j + 1 :]) * 0.1; b2[:, j + 1 :] = torch.rand_like(b2[:, j + 1 :])
    with torch.inference_mode():
        o1, _ = chunk_gated_delta_rule(qn, kn, v, g=g, beta=beta, initial_state=None, output_final_state=False, use_qk_l2norm_in_kernel=False)
        o1b, _ = chunk_gated_delta_rule(qn, kn, v, g=g, beta=beta, initial_state=None, output_final_state=False, use_qk_l2norm_in_kernel=False)
        o2, _ = chunk_gated_delta_rule(q2, k2, v2, g=g2, beta=b2, initial_state=None, output_final_state=False, use_qk_l2norm_in_kernel=False)
        r1, _ = torch_chunk_gated_delta_rule(qn, kn, v, g=g, beta=beta, initial_state=None, output_final_state=False, use_qk_l2norm_in_kernel=False)
        r2, _ = torch_chunk_gated_delta_rule(q2, k2, v2, g=g2, beta=b2, initial_state=None, output_final_state=False, use_qk_l2norm_in_kernel=False)
    d_floor = (o1.float() - o1b.float()).abs()[:, : j + 1].max().item()
    d_fla = (o1.float() - o2.float()).abs()[:, : j + 1]
    d_ref = (r1.float() - r2.float()).abs()[:, : j + 1]
    d_after = (o1.float() - o2.float()).abs()[:, j + 1 :].max().item()
    pos_fla = torch.nonzero(d_fla.amax(dim=(0, 2, 3)) > 0).flatten().tolist()
    pos_ref = torch.nonzero(d_ref.amax(dim=(0, 2, 3)) > 0).flatten().tolist()
    print(f"j={j}: fla prefix max diff {d_fla.max().item():.3g} (floor {d_floor:.3g}) at positions n={len(pos_fla)} {pos_fla[:5]}..{pos_fla[-5:]} | "
          f"torch reference prefix max diff {d_ref.max().item():.3g} at n={len(pos_ref)} {pos_ref[:5]}..{pos_ref[-5:]} | after split {d_after:.3g} | fla vs ref clean {(o1.float()-r1.float()).abs().max().item():.3g}", flush=True)
