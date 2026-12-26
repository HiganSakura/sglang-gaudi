"""Time the stock sampler's eager ops on one Gaudi card at a served shape (rows x vocabulary FP32 logits).

    HABANA_VISIBLE_MODULES=0 PT_HPU_LAZY_MODE=0 python devtools/hpu/sampler_probe.py [--rows 1] [--vocab 248320]

Each case runs ``--iters`` times between two device synchronizations; prints ms a call. A whole case is timed, not
its ops one by one (a synchronizing timer per op adds ~0.6 ms; see the perf-measurement notes).

``host wait``: the case is enqueued behind ~``--busy-ms`` of device work (as the sampler is behind the decode
replay) and the host time until it returns is printed. Near zero: asynchronous. Near the busy time: the case waits
for the device, so in the overlap scheduler the next step's host preparation no longer overlaps the device.
"""

from __future__ import annotations

import argparse
import time
from types import SimpleNamespace

import torch


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--rows", type=int, default=1)
    parser.add_argument("--vocab", type=int, default=248320)
    parser.add_argument("--iters", type=int, default=50)
    parser.add_argument("--busy-ms", type=float, default=20.0)
    args = parser.parse_args()

    import habana_frameworks.torch  # noqa: F401

    from sglang.srt.layers import sampler as sampler_module

    device = torch.device("hpu")
    rows, vocab = args.rows, args.vocab
    logits = torch.randn(rows, vocab, device=device) * 4
    temperatures = torch.ones(rows, 1, device=device)
    top_ks = torch.full((rows,), 20, dtype=torch.int32, device=device)
    top_ps = torch.full((rows,), 0.95, device=device)
    min_ps = torch.zeros(rows, device=device)
    positions = torch.zeros(rows, dtype=torch.int64, device=device)
    info = SimpleNamespace(npu_top_k_top_p_eligible=True, max_sampled_top_k=20, vocab_size=vocab)
    candidates = sampler_module._top_k_candidates(info)

    def softmax():
        x = logits.clone()
        x.div_(temperatures)
        x[:] = torch.softmax(x, dim=-1)
        return x

    probs = softmax()

    cases = {
        "argmax (greedy)": lambda: torch.argmax(logits, -1),
        "clone+div+softmax": softmax,
        "sort": lambda: probs.sort(dim=-1, descending=True),
        f"topk {candidates}": lambda: probs.topk(candidates, dim=-1, sorted=True),
        "multinomial full": lambda: torch.multinomial(probs, num_samples=1),
        "sampler full sort": lambda: sampler_module.top_k_top_p_min_p_sampling_from_probs_torch(
            probs.clone(), top_ks, top_ps, min_ps, False, None, positions
        ),
        "sampler topk": lambda: sampler_module.top_k_top_p_min_p_sampling_from_probs_torch(
            probs.clone(), top_ks, top_ps, min_ps, False, None, positions, candidates=candidates
        ),
        "softmax+sampler topk": lambda: sampler_module.top_k_top_p_min_p_sampling_from_probs_torch(
            softmax(), top_ks, top_ps, min_ps, False, None, positions, candidates=candidates
        ),
        "softmax+sampler topk+tolist": lambda: sampler_module.top_k_top_p_min_p_sampling_from_probs_torch(
            softmax(), top_ks, top_ps, min_ps, False, None, positions, candidates=candidates
        ).tolist(),
        "argmax+tolist": lambda: torch.argmax(logits, -1).tolist(),
        "exponential_": lambda: torch.empty_like(probs).exponential_(1.0),
        "masked_fill_ topk mask": lambda: probs.topk(candidates, dim=-1)[0].masked_fill_(
            torch.arange(candidates, device=device).view(1, -1) >= top_ks.view(-1, 1), 0.0
        ),
        f"multinomial {candidates}": lambda: torch.multinomial(probs.topk(candidates, dim=-1)[0], num_samples=1),
    }
    # Device work of about --busy-ms: a chain of matmuls, calibrated once.
    a = torch.randn(4096, 4096, device=device, dtype=torch.bfloat16)
    torch.hpu.synchronize()
    start = time.perf_counter()
    for _ in range(20):
        a = torch.tanh(a @ a)
    torch.hpu.synchronize()
    chain = max(1, round(args.busy_ms / ((time.perf_counter() - start) * 1e3 / 20)))

    def busy():
        nonlocal a
        for _ in range(chain):
            a = torch.tanh(a @ a)

    for name, fn in cases.items():
        for _ in range(3):
            fn()
        torch.hpu.synchronize()
        start = time.perf_counter()
        for _ in range(args.iters):
            fn()
        torch.hpu.synchronize()
        per_call = (time.perf_counter() - start) * 1e3 / args.iters
        waits = []
        for _ in range(5):
            busy()
            start = time.perf_counter()
            fn()
            waits.append((time.perf_counter() - start) * 1e3)
            torch.hpu.synchronize()
        print(f"{name:32s} {per_call:8.3f} ms   host wait {sorted(waits)[2]:7.2f} ms", flush=True)


if __name__ == "__main__":
    main()
