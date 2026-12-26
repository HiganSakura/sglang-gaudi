"""gdn_hpu.verify_chain (a speculative chain carried in values) against n native decode steps (gdn_hpu.decode_step,
the kernel that updates the pool in place), eager and compiled, on random Qwen4-35B-A3B GDN shapes.

Run with a server's environment (GC_KERNEL_PATH, SGLANG_HPU_QWEN38_NATIVE_DIR, PT_HPU_LAZY_MODE=0) on a free card:
    python gdn_verify_check.py [--steps 3] [--requests 2]
"""

import argparse

import torch


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--steps", type=int, default=3)
    parser.add_argument("--requests", type=int, default=2)
    args = parser.parse_args()
    import habana_frameworks.torch  # noqa: F401

    from sglang.srt.hardware_backend.hpu import gdn_native
    from sglang.srt.layers.attention.linear.kernels import gdn_hpu

    gdn_native.load()
    torch.manual_seed(0)
    device = "hpu"
    heads, value_heads, width = 16, 32, 4
    dim = (2 * heads + value_heads) * 128
    layers, slots = 2, 8
    B, n = args.requests, args.steps
    pool = (torch.randn(layers, slots, value_heads, 128, 128) * 0.05).to(device)
    conv_pool = torch.randn(slots, width - 1, dim, dtype=torch.bfloat16).to(device)
    conv_weights = (torch.randn(dim, width) * 0.3).to(torch.bfloat16).to(device)
    A_log = torch.randn(value_heads).to(device)
    dt_bias = torch.randn(value_heads).to(device)
    mixed = torch.randn(B, n, dim, dtype=torch.bfloat16).to(device)
    a = torch.randn(B, n, value_heads, dtype=torch.bfloat16).to(device)
    b = torch.randn(B, n, value_heads, dtype=torch.bfloat16).to(device)
    cache = torch.tensor([3, 5][:B], dtype=torch.int32).to(device)
    layer = 1
    offset = torch.tensor(layer * slots, dtype=torch.int32).to(device)

    ref_pool, ref_conv = pool.clone(), conv_pool.clone()
    step = torch.compile(gdn_hpu._decode_step_graph, backend="hpu_backend", dynamic=False)
    ref_out, ref_states = [], []
    for t in range(n):
        out = step(mixed[:, t], a[:, t], b[:, t], ref_conv, conv_weights, None, A_log, dt_bias, ref_pool, cache, offset)
        ref_out.append(out[0].cpu())
        ref_states.append(ref_pool[layer].index_select(0, cache.long()).cpu())
    torch.hpu.synchronize()

    def chain(mixed, a, b, window, state):
        return gdn_hpu.verify_chain(
            mixed, a, b, window=window, state=state, conv_weights=conv_weights, conv_bias=None, activation="silu",
            A_log=A_log, dt_bias=dt_bias,
        )

    window = conv_pool.index_select(0, cache.long())
    state = pool.flatten(0, 1).index_select(0, cache.long() + offset)
    for name, fn in (("eager", chain), ("compiled", torch.compile(chain, backend="hpu_backend", dynamic=False))):
        outs, states, windows = fn(mixed, a, b, window, state)
        for t in range(n):
            out_err = (outs[:, t].float().cpu() - ref_out[t].float()).abs().max().item()
            state_err = (states[:, t].cpu() - ref_states[t]).abs().max().item()
            print(f"{name} step {t}: out max err {out_err:.3e} (|out| {ref_out[t].float().abs().max():.3f}), "
                  f"state max err {state_err:.3e}")
        print(f"{name} final window max err {(windows[:, -1].float().cpu() - ref_conv.index_select(0, cache.long()).float().cpu()).abs().max().item():.3e}")


if __name__ == "__main__":
    main()
