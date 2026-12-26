"""Qwen4-35B-A3B routed experts on one Gaudi2 card: the BF16 path against FP8 E4M3 (Gaudi2 range, per-channel scales).

    HABANA_VISIBLE_MODULES=0 PT_HPU_LAZY_MODE=0 python devtools/hpu/moe_fp8_probe.py [--tokens 1 8 2048]

Every variant is compiled (``hpu_backend``, static shapes) as the server compiles its decode parts, and run over
``--layers`` distinct weight sets chained in one graph (so a layer's weights are not still in the cache and the launch
is amortized). Prints us a layer and
the error against an FP32 reference of the BF16 weights (relative Frobenius norm).

Variants:
  bf16        moe_bf16.routed_experts (the serving path for BF16 experts)
  fp8         moe_bf16.routed_experts with the FP8 experts in the checkpoint layout (gathered decode, dense blocks)
  fused-fp8   torch.ops.hpu.mixture_of_experts.fp8_fused_weights_dynamic (Habana's MoE op, per-channel weight scales)
  gather-w8a8 the BF16 path's gather with FP8 weights; activations quantized per row; FP8 batched GEMMs
  dense-w8a8  every token through every expert (moe_bf16's prefill form) with FP8 GEMMs
  gather-w8   the gathered FP8 weights dequantized to BF16, BF16 batched GEMMs (weights only quantized)
  inplace     moe_fp8_inplace.inplace_experts_fp8: the FP8 experts in the in-place layout; up to 16 tokens the TPC kernel
              reads each routed expert in place (csrc/hpu/flashinfer_gaudi moe_fp8_gemv), more tokens run the
              grouped GEMMs over the routed (token, expert) pairs (moe_fp8_inplace.grouped_experts_fp8); needs
              GC_KERNEL_PATH and --native-dir
"""

from __future__ import annotations

import argparse
import os
import time

import torch
import torch.nn.functional as F

FP8_MAX = 240.0  # Gaudi2 E4M3 (float8_e4m3fnuz's maximum); the bridge mishandles float8_e4m3fn's top binade


def quantize_channels(w: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """[..., out, in] -> FP8 [..., out, in], FP32 scales [..., out] (dequantized = fp8 * scale)."""
    scale = w.abs().amax(-1).float().clamp_min(1e-12) / FP8_MAX
    q = (w.float() / scale.unsqueeze(-1)).clamp(-FP8_MAX, FP8_MAX).to(torch.float8_e4m3fn)
    return q, scale


def quantize_rows(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    scale = (x.abs().amax(-1, keepdim=True).float() + 1e-8) / FP8_MAX
    return torch.ops.hpu.cast_to_fp8_v2(x, scale.reciprocal(), False, False, torch.float8_e4m3fn)[0], scale


def reference(x, w13, w2, ids, weights):
    x, w13, w2 = x.float(), w13.float(), w2.float()
    out = torch.zeros_like(x)
    for t in range(x.shape[0]):
        for j in range(ids.shape[1]):
            e = int(ids[t, j])
            gate, up = (w13[e] @ x[t]).chunk(2)
            out[t] += float(weights[t, j]) * (w2[e] @ (F.silu(gate) * up))
    return out


def gather_w8a8(x, w13, s13, w2, s2, ids, weights):
    tokens, top_k = ids.shape
    routes = ids.reshape(-1)
    xq, xs = quantize_rows(x)
    xq = xq.unsqueeze(1).expand(tokens, top_k, x.shape[-1]).reshape(tokens * top_k, 1, -1)
    xs = xs.unsqueeze(1).expand(tokens, top_k, 1).reshape(tokens * top_k, 1, 1)
    h = torch.ops.hpu.fp8_gemm_v2(xq, False, w13.index_select(0, routes), True, None, torch.bfloat16)
    h = h.float() * xs * s13.index_select(0, routes).unsqueeze(1)
    gate, up = h.chunk(2, dim=-1)
    act = (F.silu(gate) * up).to(torch.bfloat16)  # [R, 1, I]
    aq, as_ = quantize_rows(act.reshape(tokens * top_k, -1))
    o = torch.ops.hpu.fp8_gemm_v2(aq.unsqueeze(1), False, w2.index_select(0, routes), True, None, torch.bfloat16)
    o = o.float() * as_.unsqueeze(1) * s2.index_select(0, routes).unsqueeze(1)
    return (o.reshape(tokens, top_k, -1) * weights.float().unsqueeze(-1)).sum(1).to(x.dtype)


def dense_w8a8(x, w13, s13, w2, s2, ids, weights):
    """Every token through every expert (moe_bf16._all_experts) with FP8 GEMMs."""
    tokens = x.shape[0]
    experts, rows, hidden = w13.shape
    xq, xs = quantize_rows(x)
    h = torch.ops.hpu.fp8_gemm_v2(
        xq, False, w13.reshape(experts * rows, hidden), True, None, torch.bfloat16,
        A_scale_inv=xs, B_scale_inv=s13.reshape(1, -1),
    )
    gate, up = h.reshape(tokens, experts, rows).chunk(2, dim=-1)
    act = (F.silu(gate) * up).transpose(0, 1).contiguous()  # [E, T, I]
    aq, as_ = quantize_rows(act)
    o = torch.ops.hpu.fp8_gemm_v2(aq, False, w2, True, None, torch.bfloat16)  # [E, T, H]
    o = o.float() * as_ * s2.unsqueeze(1)
    route_weights = weights.float().new_zeros(tokens, experts).scatter(1, ids, weights.float())
    routed = torch.zeros(tokens, experts, dtype=torch.bool, device=x.device).scatter(
        1, ids, torch.ones_like(ids, dtype=torch.bool)
    )
    o = torch.where(routed.t().unsqueeze(-1), o, torch.zeros_like(o))
    return (o * route_weights.t().unsqueeze(-1)).sum(0).to(x.dtype)


def gather_w8(x, w13, s13, w2, s2, ids, weights):
    tokens, top_k = ids.shape
    routes = ids.reshape(-1)
    g13 = (w13.index_select(0, routes).to(torch.bfloat16) * s13.index_select(0, routes).unsqueeze(-1).to(torch.bfloat16))
    g2 = (w2.index_select(0, routes).to(torch.bfloat16) * s2.index_select(0, routes).unsqueeze(-1).to(torch.bfloat16))
    xr = x.unsqueeze(1).expand(tokens, top_k, x.shape[-1]).reshape(tokens * top_k, -1, 1)
    gate, up = torch.bmm(g13, xr).squeeze(-1).chunk(2, dim=-1)
    o = torch.bmm(g2, (F.silu(gate) * up).unsqueeze(-1)).reshape(tokens, top_k, -1)
    return (o.float() * weights.float().unsqueeze(-1)).sum(1).to(x.dtype)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--tokens", type=int, nargs="+", default=[1, 4, 8, 2048])
    parser.add_argument("--layers", type=int, default=4)
    parser.add_argument("--iters", type=int, default=20)
    parser.add_argument("--variants", nargs="+", default=["bf16", "fused-fp8", "gather-w8a8", "gather-w8"])
    parser.add_argument(
        "--trace", help="write a torch-profiler trace of 5 chained calls a variant here (boot with "
        "HABANA_PROFILE=profile_api_light; read with devtools/hpu/hpu_step_trace.py)"
    )
    parser.add_argument("--native-dir", help="built flashinfer_gaudi libraries (for the inplace variant)")
    args = parser.parse_args()
    if args.native_dir:
        import glob

        assert os.environ.get("GC_KERNEL_PATH") == os.path.join(args.native_dir, "libflashinfer_gaudi_kernels.so")
        torch.ops.load_library(glob.glob(os.path.join(args.native_dir, "flashinfer_gaudi_ops*.so"))[0])

    import habana_frameworks.torch  # noqa: F401

    from sglang.srt.hardware_backend.hpu import moe_bf16, moe_fp8_inplace

    device = torch.device("hpu")
    experts, hidden, inter, top_k = 256, 2048, 512, 8
    torch.manual_seed(0)
    layers = []
    for _ in range(args.layers):
        w13 = (torch.randn(experts, 2 * inter, hidden) * 0.02).to(torch.bfloat16)
        w2 = (torch.randn(experts, hidden, inter) * 0.02).to(torch.bfloat16)
        q13, s13 = quantize_channels(w13)
        q2, s2 = quantize_channels(w2)
        layer = {
            "w13": w13.to(device), "w2": w2.to(device),
            "q13": q13.to(device), "s13": s13.to(device), "q2": q2.to(device), "s2": s2.to(device),
            "cpu13": w13, "cpu2": w2,
        }
        if "inplace" in args.variants:
            layer["inplace"] = moe_fp8_inplace.to_inplace_layout(layer["q13"], layer["s13"], layer["q2"], layer["s2"])
        layer["l13"] = list(layer["q13"].unbind(0))
        layer["l2"] = list(layer["q2"].unbind(0))
        layer["ls13"] = list(layer["s13"].unbind(0))
        layer["ls2"] = list(layer["s2"].unbind(0))
        layers.append(layer)

    def fused(x, l, ids, weights):
        return torch.ops.hpu.mixture_of_experts.fp8_fused_weights_dynamic(
            x, ids, weights.to(x.dtype), l["l13"], l["l2"],
            torch.ones((), device=x.device, dtype=torch.float32), l["ls13"], l["ls2"],
            True, "silu", 0, experts - 1,
        )

    runners = {
        "bf16": lambda x, l, ids, w: moe_bf16.routed_experts(
            hidden_states=x, w13=l["w13"], w2=l["w2"], topk_ids=ids, topk_weights=w
        ),
        "fused-fp8": fused,
        "gather-w8a8": lambda x, l, ids, w: gather_w8a8(x, l["q13"], l["s13"], l["q2"], l["s2"], ids, w),
        "dense-w8a8": lambda x, l, ids, w: dense_w8a8(x, l["q13"], l["s13"], l["q2"], l["s2"], ids, w),
        "fp8": lambda x, l, ids, w: moe_bf16.routed_experts(
            hidden_states=x, w13=l["q13"], w2=l["q2"], topk_ids=ids, topk_weights=w, w13_scale=l["s13"], w2_scale=l["s2"]
        ),
        "inplace": lambda x, l, ids, w: moe_fp8_inplace.inplace_experts_fp8(
            x, l["inplace"][0], l["inplace"][2], ids, w,
            s13=l["s13"], s13k=l["inplace"][1], s2=l["s2"], s2b=l["inplace"][3],
        ),
        "gather-w8": lambda x, l, ids, w: gather_w8(x, l["q13"], l["s13"], l["q2"], l["s2"], ids, w),
    }
    for tokens in args.tokens:
        x_cpu = torch.randn(tokens, hidden).to(torch.bfloat16)
        ids_cpu = torch.stack([torch.randperm(experts)[:top_k] for _ in range(tokens)])
        w_cpu = torch.softmax(torch.randn(tokens, top_k), -1)
        check = min(tokens, 8)
        ref = reference(x_cpu[:check], layers[0]["cpu13"], layers[0]["cpu2"], ids_cpu[:check], w_cpu[:check])
        x, ids, w = x_cpu.to(device), ids_cpu.to(device), w_cpu.to(device)
        for name in args.variants:
            fn = torch.compile(runners[name], backend="hpu_backend", dynamic=False)
            try:
                out = fn(x, layers[0], ids, w)
                torch.hpu.synchronize()
            except Exception as error:  # noqa: BLE001 - report and go on to the next variant
                print(f"tokens {tokens:5d} {name:12s} FAILED: {type(error).__name__}: {str(error)[:200]}", flush=True)
                continue
            err = ((out[:check].float().cpu() - ref).norm() / ref.norm()).item()
            # Every layer in one compiled graph (each feeds the next), so the time is the card's, not the launch's.
            step = runners[name]

            def chain(x, layers, ids, w, step=step):
                for layer in layers:
                    x = x + step(x, layer, ids, w)
                return x

            chained = torch.compile(chain, backend="hpu_backend", dynamic=False)
            for _ in range(3):
                chained(x, layers, ids, w)
            torch.hpu.synchronize()
            start = time.perf_counter()
            for _ in range(args.iters):
                chained(x, layers, ids, w)
            torch.hpu.synchronize()
            us = (time.perf_counter() - start) * 1e6 / args.iters / len(layers)
            print(f"tokens {tokens:5d} {name:12s} {us:8.1f} us a layer   rel err {err:.5f}", flush=True)
            if args.trace:
                activities = [torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.HPU]
                with torch.profiler.profile(activities=activities) as profiler:
                    for _ in range(5):
                        chained(x, layers, ids, w)
                        torch.hpu.synchronize()
                os.makedirs(args.trace, exist_ok=True)
                profiler.export_chrome_trace(os.path.join(args.trace, f"{name}-{tokens}.trace.json"))


if __name__ == "__main__":
    main()
