"""Qwen4 gated-residual hyper-connections on one Gaudi2 card: the tensor ops against the hc_* TPC kernels
(hardware_backend/hpu/hc_fused.py), as a decode layer runs them (attention mix, combine + MLP mix, combine).

    HABANA_VISIBLE_MODULES=0 PT_HPU_LAZY_MODE=0 PT_HPU_RECIPE_CACHE_CONFIG= SGLANG_HPU_QWEN38_NATIVE_DIR=DIR \
    GC_KERNEL_PATH=DIR/libflashinfer_gaudi_kernels.so python devtools/hpu/hc_probe.py [--tokens 1 4 8]

Both variants are compiled (``hpu_backend``, static shapes) and run over ``--layers`` layers of distinct weights
chained in one graph. Prints us a layer (two hyper-connection points) and the fused output's error against the
tensor ops (relative Frobenius norm, after all layers). ``--trace DIR`` writes a profiler trace of each (boot with
HABANA_PROFILE=profile_api_light; read with hpu_step_trace.py for node counts).
"""

from __future__ import annotations

import argparse
import os
import time

import torch


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--tokens", type=int, nargs="+", default=[1, 4, 8])
    parser.add_argument("--layers", type=int, default=40)
    parser.add_argument("--iters", type=int, default=20)
    parser.add_argument("--trace")
    parser.add_argument("--same-weights", action="store_true", help="every layer uses layer 0's weights")
    args = parser.parse_args()

    import habana_frameworks.torch  # noqa: F401

    from sglang.srt.hardware_backend.hpu import hc_fused
    from sglang.srt.layers.hyperconnection import GatedResidual, HyperConnectionConfig

    hc_fused.load()
    device = torch.device("hpu")
    torch.manual_seed(0)
    config = HyperConnectionConfig(
        hc_count=4, hidden_size=2048, params_dtype=torch.bfloat16, hc_lowrank=256, rms_norm_eps=1e-6,
        hc_per_branch_norm=True,
    )
    pairs, modules = [], []
    for _ in range(args.layers):
        pair = []
        for _ in range(2):
            module = GatedResidual(config).to(torch.bfloat16)  # the server builds its layers in the model dtype
            with torch.no_grad():
                module.hc_norm.weight.copy_(torch.randn(8192) * 0.1)
                module.input_mix_weight_down.weight.copy_(torch.randn(256, 8192) * 0.02)
                module.input_mix_weight_up.weight.copy_(torch.randn(8192, 256) * 0.1)
                module.block_inject_weight.weight.copy_(torch.randn(4, 8192) * 0.02)
            module = module.to(device)
            module.fuse_inject_into_down()
            modules.append(module)
            pair.append(module)
        pairs.append(pair)

    if args.same_weights:
        pairs = [pairs[0]] * args.layers

    def layer_step(h, attn, mlp):
        mixed, residual = attn.mix(h)
        mixed, residual = attn.combine_mix(mixed, residual, mlp)
        return mlp.combine(mixed, residual)

    def chain(h):
        for attn, mlp in pairs:
            h = layer_step(h, attn, mlp)
        return h

    for tokens in args.tokens:
        h = torch.randn(tokens, 8192).to(torch.bfloat16).to(device)
        outputs = {}
        for name in ("tensor-ops", "kernels"):
            for module in modules:
                module._hc_fused = name == "kernels"
            torch._dynamo.reset()
            chained = torch.compile(chain, backend="hpu_backend", dynamic=False)
            outputs[name] = chained(h).float().cpu()
            for _ in range(3):
                chained(h)
            torch.hpu.synchronize()
            start = time.perf_counter()
            for _ in range(args.iters):
                chained(h)
            torch.hpu.synchronize()
            us = (time.perf_counter() - start) * 1e6 / args.iters / args.layers
            ref = outputs["tensor-ops"]
            err = ((outputs[name] - ref).norm() / ref.norm()).item()
            print(f"tokens {tokens:3d} {name:10s} {us:8.1f} us a layer   rel err vs tensor ops {err:.5f}", flush=True)
            if args.trace:
                activities = [torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.HPU]
                with torch.profiler.profile(activities=activities) as profiler:
                    for _ in range(3):
                        chained(h)
                        torch.hpu.synchronize()
                os.makedirs(args.trace, exist_ok=True)
                profiler.export_chrome_trace(os.path.join(args.trace, f"{name}-{tokens}.trace.json"))


if __name__ == "__main__":
    with torch.no_grad():
        main()
