"""Qwen4 GDN decode on one Gaudi2 card: the tensor ops around the native recurrent step (conv window, SiLU, gating,
gated output norm - gdn_hpu._decode_step_graph + the RMSNormGated reference) against the fused kernels
gdn_native.conv_gate / gated_norm, as a decode layer runs them (the input/output projections excluded).

    HABANA_VISIBLE_MODULES=0 PT_HPU_LAZY_MODE=0 PT_HPU_RECIPE_CACHE_CONFIG= SGLANG_HPU_QWEN38_NATIVE_DIR=DIR \
    GC_KERNEL_PATH=DIR/libflashinfer_gaudi_kernels.so python devtools/hpu/gdn_fused_probe.py [--tokens 1 4 8]

Both variants are compiled (``hpu_backend``, static shapes) and run over ``--layers`` layers chained in one graph.
Prints us a layer (wall, host launch included: read device time from ``--trace DIR`` with hpu_step_trace.py), then
each variant's output and state errors after one step from the same state against the PyTorch reference
(``gdn_hpu._decode_step_torch`` + ``rms_norm_ref``, eager; relative Frobenius norm; conv windows must match exactly).
``kernels-view`` passes the conv pool as a view (a slice of a larger pool).
"""

from __future__ import annotations

import argparse
import os
import time

import torch
import torch.nn.functional as F

K_HEADS, V_HEADS, DIM = 16, 32, 128
WIDTH = (2 * K_HEADS + V_HEADS) * DIM  # q | k | v
VALUE = V_HEADS * DIM


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--tokens", type=int, nargs="+", default=[1, 4, 8])
    parser.add_argument("--layers", type=int, default=30)
    parser.add_argument("--slots", type=int, default=16)
    parser.add_argument("--iters", type=int, default=20)
    parser.add_argument("--trace", help="write a profiler trace of each variant here (boot with HABANA_PROFILE=profile_api_light)")
    args = parser.parse_args()

    import habana_frameworks.torch  # noqa: F401

    from sglang.kernels.ops.attention.fla.layernorm_gated import rms_norm_ref
    from sglang.srt.hardware_backend.hpu import gdn_native
    from sglang.srt.layers.attention.linear.kernels import gdn_hpu

    gdn_native.load()
    device = torch.device("hpu")
    torch.manual_seed(0)
    layers, slots = args.layers, args.slots
    conv_weights = [(torch.randn(WIDTH, 4) * 0.3).to(torch.bfloat16).to(device) for _ in range(layers)]
    a_logs = [(torch.rand(V_HEADS) * 3).to(device) for _ in range(layers)]
    dt_biases = [(torch.randn(V_HEADS)).to(torch.bfloat16).to(device) for _ in range(layers)]
    norm_weights = [(1 + torch.randn(DIM) * 0.1).to(torch.bfloat16).to(device) for _ in range(layers)]
    taps = [w.t().contiguous() for w in conv_weights]
    neg_exp_a = [-torch.exp(a) for a in a_logs]
    dt_f32 = [d.float() for d in dt_biases]
    conv0 = torch.randn(layers, slots, 3, WIDTH).to(torch.bfloat16)
    ssm0 = torch.randn(layers, slots, V_HEADS, DIM, DIM) * 0.05

    def ref_layer(qkvz, ba, conv, ssm, slot, layer):
        b, a = ba.split([V_HEADS, V_HEADS], dim=-1)
        core = gdn_hpu._decode_step_graph(
            qkvz[:, :WIDTH], a.contiguous(), b.contiguous(), conv, conv_weights[layer], None, a_logs[layer],
            dt_biases[layer], ssm, slot, layer * slots,
        )
        core = core.reshape(-1, DIM)
        z = qkvz[:, WIDTH:].reshape(-1, DIM)
        out = rms_norm_ref(core, norm_weights[layer], None, z=z, eps=1e-6, activation="sigmoid")
        return out.reshape(qkvz.shape[0], VALUE)

    def fused_layer(qkvz, ba, conv_rows, ssm, slot, layer):
        indices = (slot + layer * slots).to(torch.int32)
        mixed, decay, beta = gdn_native.conv_gate(qkvz, conv_rows, taps[layer], indices, ba, neg_exp_a[layer], dt_f32[layer])
        core = gdn_native.decode_in_place(mixed, decay, beta, ssm_pool=ssm, indices=indices)
        return gdn_native.gated_norm(core.reshape(core.shape[0], -1), qkvz, norm_weights[layer], 1e-6, WIDTH, False)

    def ref_chain(qkvzs, bas, convs, ssm, slot):
        return torch.stack([ref_layer(qkvzs[l], bas[l], convs[l], ssm, slot, l) for l in range(layers)])

    def fused_chain(qkvzs, bas, conv_rows, ssm, slot):
        return torch.stack([fused_layer(qkvzs[l], bas[l], conv_rows, ssm, slot, l) for l in range(layers)])

    for tokens in args.tokens:
        qkvzs = [torch.randn(tokens, WIDTH + VALUE).to(torch.bfloat16).to(device) for _ in range(layers)]
        bas = [(torch.randn(tokens, 2 * V_HEADS) * 2).to(torch.bfloat16).to(device) for _ in range(layers)]
        slot = torch.randperm(slots)[:tokens].to(torch.int32).to(device)
        # The front kernel's outputs one by one against the tensor ops (layer 0, compiled alike).
        def front_ref(qkvz, ba, conv, slot):
            index = slot.long()
            window = torch.cat([conv.index_select(0, index), qkvz[:, :WIDTH].unsqueeze(1)], dim=1)
            mixed = F.silu((window.float() * conv_weights[0].float().t()).sum(1)).to(torch.bfloat16)
            b, a = ba.split([V_HEADS, V_HEADS], dim=-1)
            g = -torch.exp(a_logs[0].float()) * F.softplus(a.float() + dt_biases[0].float(), beta=1.0, threshold=20.0)
            return mixed, torch.exp(g), torch.sigmoid(b.float()).to(torch.bfloat16)

        def front_kernel(qkvz, ba, conv_pool, slot):
            return gdn_native.conv_gate(qkvz, conv_pool, taps[0], slot.to(torch.int32), ba, neg_exp_a[0], dt_f32[0])

        torch._dynamo.reset()
        rm, rd, rb = torch.compile(front_ref, backend="hpu_backend", dynamic=False)(
            qkvzs[0], bas[0], conv0[0].clone().to(device), slot)
        km, kd, kb = torch.compile(front_kernel, backend="hpu_backend", dynamic=False)(
            qkvzs[0], bas[0], conv0.clone().to(device), slot)
        rm, rd, rb, km, kd, kb = (t.float().cpu() for t in (rm, rd, rb, km, kd, kb))
        a64 = bas[0][:, V_HEADS:].double().cpu() + dt_biases[0].double().cpu()
        exact = torch.exp(-torch.exp(a_logs[0].double().cpu()) * F.softplus(a64, beta=1.0, threshold=20.0))
        print(f"tokens {tokens:3d} decay max rel err vs float64: tensor ops "
              f"{((rd.double() - exact).abs() / exact).max().item():.2e}, kernel "
              f"{((kd.double() - exact).abs() / exact).max().item():.2e}", flush=True)
        print(f"tokens {tokens:3d} front: mixed bf16 mismatches {(rm != km).sum().item()}/{rm.numel()}, "
              f"decay max rel err {((kd - rd).abs() / rd.abs().clamp_min(1e-30)).max().item():.2e} "
              f"(1 - decay min {(1 - rd).min().item():.2e}), beta mismatches {(rb != kb).sum().item()}/{rb.numel()}",
              flush=True)
        results = {}
        # PyTorch reference (eager, untimed): causal_conv1d_update + gating + recurrent_step + the norm reference.
        ssm = ssm0.to(device)
        convs = [conv0[l].clone().to(device) for l in range(layers)]
        outs = []
        for l in range(layers):
            b, a = bas[l].split([V_HEADS, V_HEADS], dim=-1)
            core = gdn_hpu._decode_step_torch(
                qkvzs[l][:, :WIDTH].contiguous(), a.contiguous(), b.contiguous(), conv_states=convs[l],
                conv_weights=conv_weights[l], conv_bias=None, activation="silu", A_log=a_logs[l],
                dt_bias=dt_biases[l], ssm_pool=ssm, pool_layer=l, cache_indices=slot.long(),
            ).reshape(-1, DIM)
            z = qkvzs[l][:, WIDTH:].reshape(-1, DIM)
            outs.append(rms_norm_ref(core.to(torch.bfloat16), norm_weights[l], None, z=z, eps=1e-6,
                                     activation="sigmoid").reshape(tokens, VALUE))
        results["reference"] = (torch.stack(outs).float().cpu(), torch.stack(convs).cpu(), ssm.cpu())
        # kernels-view: the conv pool reaches the graph as a view (a slice of a larger pool) - the server's trap.
        for name in ("tensor-ops", "kernels", "kernels-view"):
            ssm = ssm0.to(device)
            if name == "tensor-ops":
                convs = [conv0[l].clone().to(device) for l in range(layers)]
                state = convs
                step = ref_chain
            elif name == "kernels":
                conv_rows = conv0.to(device)
                state = conv_rows
                step = fused_chain
            else:
                conv_rows = torch.cat([conv0[:1], conv0]).to(device)[1:]
                state = conv_rows
                step = fused_chain
            torch._dynamo.reset()
            compiled = torch.compile(step, backend="hpu_backend", dynamic=False)
            out = compiled(qkvzs, bas, state, ssm, slot).float().cpu()
            conv_after = (torch.stack(convs) if name == "tensor-ops" else conv_rows).cpu()
            results[name] = (out, conv_after, ssm.cpu())
            if name == "kernels-view":
                continue
            for _ in range(3):
                compiled(qkvzs, bas, state, ssm, slot)
            torch.hpu.synchronize()
            start = time.perf_counter()
            for _ in range(args.iters):
                compiled(qkvzs, bas, state, ssm, slot)
            torch.hpu.synchronize()
            us = (time.perf_counter() - start) * 1e6 / args.iters / layers
            print(f"tokens {tokens:3d} {name:10s} {us:8.1f} us a layer", flush=True)
            if args.trace:
                activities = [torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.HPU]
                with torch.profiler.profile(activities=activities) as profiler:
                    for _ in range(3):
                        compiled(qkvzs, bas, state, ssm, slot)
                        torch.hpu.synchronize()
                os.makedirs(args.trace, exist_ok=True)
                profiler.export_chrome_trace(os.path.join(args.trace, f"{name}-{tokens}.trace.json"))
        rel = lambda x, y: ((x.float() - y.float()).norm() / y.float().norm()).item()  # noqa: E731
        ro, rc, rs = results["reference"]
        for name in ("tensor-ops", "kernels", "kernels-view"):
            fo, fc, fs = results[name]
            print(f"tokens {tokens:3d} {name:12s} vs reference: out rel err {rel(fo, ro):.2e}  max abs "
                  f"{(fo - ro).abs().max().item():.3e}  conv windows equal {torch.equal(fc, rc)}  state rel err "
                  f"{rel(fs, rs):.2e}", flush=True)

if __name__ == "__main__":
    with torch.no_grad():
        main()
