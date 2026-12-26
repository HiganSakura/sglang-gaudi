"""Qwen4 MoE router on one Gaudi2 card: torch.topk of the logits + a k-wide softmax (fused_topk_torch_native, what
decode ran) against the moe_route_topk TPC kernel (hardware_backend/hpu/route_topk.py).

    HABANA_VISIBLE_MODULES=0 PT_HPU_LAZY_MODE=0 PT_HPU_RECIPE_CACHE_CONFIG= SGLANG_HPU_QWEN38_NATIVE_DIR=DIR \
    GC_KERNEL_PATH=DIR/libflashinfer_gaudi_kernels.so python devtools/hpu/route_topk_probe.py [--tokens 1 8]

Both compiled (``hpu_backend``, static shapes) over ``--layers`` routers chained in one graph (each layer's logits
shifted by the previous layer's top weight, so the calls depend on each other). Prints us a layer (wall; device time
from ``--trace DIR`` with hpu_step_trace.py), then id agreement (sets per token, ties allowed) and the weights' max
error against the torch path.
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
    parser.add_argument("--experts", type=int, default=256)
    parser.add_argument("--top-k", type=int, default=8)
    parser.add_argument("--iters", type=int, default=20)
    parser.add_argument("--trace")
    args = parser.parse_args()

    import habana_frameworks.torch  # noqa: F401

    from sglang.srt.hardware_backend.hpu import gdn_native, route_topk

    gdn_native.load()
    device = torch.device("hpu")
    torch.manual_seed(0)
    k = args.top_k

    def torch_router(logits):
        values, ids = torch.topk(logits.float(), k, dim=-1)
        return values.softmax(dim=-1), ids

    def kernel_router(logits):
        return route_topk.route_topk(logits, k)

    def chain(router, logits_list):
        outs, shift = [], None
        for logits in logits_list:
            if shift is not None:
                logits = (logits.float() + shift).to(torch.bfloat16)
            weights, ids = router(logits)
            shift = weights[:, :1] * 1e-3
            outs.append((weights, ids))
        return [w for w, _ in outs], [i for _, i in outs]

    for tokens in args.tokens:
        logits_list = [torch.randn(tokens, args.experts).to(torch.bfloat16).to(device) for _ in range(args.layers)]
        results = {}
        for name, router in (("torch", torch_router), ("kernel", kernel_router)):
            torch._dynamo.reset()
            compiled = torch.compile(lambda x, r=router: chain(r, x), backend="hpu_backend", dynamic=False)
            weights, ids = compiled(logits_list)
            results[name] = ([w.cpu() for w in weights], [i.long().cpu() for i in ids])
            for _ in range(3):
                compiled(logits_list)
            torch.hpu.synchronize()
            start = time.perf_counter()
            for _ in range(args.iters):
                compiled(logits_list)
            torch.hpu.synchronize()
            us = (time.perf_counter() - start) * 1e6 / args.iters / args.layers
            print(f"tokens {tokens:3d} {name:7s} {us:8.1f} us a layer", flush=True)
            if args.trace:
                activities = [torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.HPU]
                with torch.profiler.profile(activities=activities) as profiler:
                    for _ in range(3):
                        compiled(logits_list)
                        torch.hpu.synchronize()
                os.makedirs(args.trace, exist_ok=True)
                profiler.export_chrome_trace(os.path.join(args.trace, f"route-{name}-{tokens}.trace.json"))
        (tw, ti), (kw, ki) = results["torch"], results["kernel"]
        same = sum(
            set(a.tolist()) == set(b.tolist())
            for layer_t, layer_k in zip(ti, ki)
            for a, b in zip(layer_t, layer_k)
        )
        order = sum(torch.equal(a, b) for a, b in zip(ti, ki))
        err = max((a - b).abs().max().item() for a, b in zip(tw, kw))
        print(f"tokens {tokens:3d} id sets equal {same}/{tokens * args.layers}, layers in identical order "
              f"{order}/{args.layers}, weights max abs err {err:.2e}", flush=True)


if __name__ == "__main__":
    with torch.no_grad():
        main()
