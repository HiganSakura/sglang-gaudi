"""QSA decode selection on one Gaudi2 card: the torch path the indexer ran (qsa_fast_topk's torch.topk over the table
width + expand_packed_qsa_block_indices) + the position -> cache row lookup decode_attend ran, against the qsa_select TPC kernels
(hardware_backend/hpu/qsa_select.py). The cache row map is a random permutation.

    HABANA_VISIBLE_MODULES=0 PT_HPU_LAZY_MODE=0 PT_HPU_RECIPE_CACHE_CONFIG= SGLANG_HPU_QWEN38_NATIVE_DIR=DIR \
    GC_KERNEL_PATH=DIR/libflashinfer_gaudi_kernels.so python devtools/hpu/qsa_select_probe.py [--rows 1 8]

Each case: rows of random scores over a --width-block table (the 32K table is 8192 blocks) with complete-group counts
--lengths (also +1..3 open-group tokens). Checks, per row, the kernel's position set against the torch path's (exact
for distinct scores; with --ties, scores rounded so many tie, it checks the count and that every kept block scores
at least every dropped one), then times both over --layers chained calls in one compiled graph (wall us a layer;
--trace DIR writes device traces for hpu_step_trace.py).
"""

from __future__ import annotations

import argparse
import os
import time

import torch


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--rows", type=int, nargs="+", default=[1, 8])
    parser.add_argument("--width", type=int, default=8192, help="score columns (the 1M table has 262160)")
    parser.add_argument("--lengths", type=int, nargs="+", default=[3, 300, 512, 513, 2000, 8192])
    parser.add_argument("--block-topk", type=int, default=512)
    parser.add_argument("--layers", type=int, default=10)
    parser.add_argument("--iters", type=int, default=20)
    parser.add_argument("--ties", action="store_true")
    parser.add_argument("--trace")
    args = parser.parse_args()

    import habana_frameworks.torch  # noqa: F401

    from sglang.srt.hardware_backend.hpu import gdn_native, qsa_select
    from sglang.srt.layers.attention.qsa.kernel import expand_packed_qsa_block_indices, qsa_fast_topk

    gdn_native.load()
    device = torch.device("hpu")
    torch.manual_seed(0)
    k = args.block_topk

    def torch_select(scores, lengths, positions, seq, table):
        masked = scores.masked_fill(torch.arange(scores.shape[1], device=scores.device) >= lengths[:, None],
                                    -float("inf"))
        blocks = qsa_fast_topk(masked, torch.zeros_like(lengths), lengths, topk=k)
        tokens = expand_packed_qsa_block_indices(blocks, positions, seq, compress_ratio=4, token_topk=4 * k)
        valid = (tokens >= 0) & (tokens < seq.unsqueeze(1))
        safe = tokens.clamp(min=0, max=table.shape[1] - 1).long()
        return torch.where(valid, table.gather(1, safe), -1)

    def kernel_select(scores, lengths, positions, seq, table):
        return qsa_select.select_decode_slots(scores, lengths, positions, seq, table, block_topk=k)

    def chain(select, scores_list, lengths, positions, seq, table):
        outs, shift = [], None
        for scores in scores_list:
            if shift is not None:
                scores = scores + shift
            out = select(scores, lengths, positions, seq, table)
            shift = (out[:, :1] >= -1).float()  # 1.0 on both paths; only a dependency
            outs.append(out)
        return outs

    for rows in args.rows:
        for length in args.lengths:
            lengths = torch.full((rows,), length, dtype=torch.int32)
            lengths[1::2] = torch.clamp(lengths[1::2] - 7, min=0)
            open_tokens = torch.arange(rows, dtype=torch.int32) % 4
            seq = lengths * 4 + open_tokens
            positions = seq - 1
            scores_list = []
            for _ in range(args.layers):
                scores = torch.rand(rows, args.width) * 10
                if args.ties:
                    scores = (scores * 4).round() / 4
                scores_list.append(scores)
            # The table covers the open group past the last complete one.
            table = torch.stack([torch.randperm(args.width * 4 + 4) for _ in range(rows)]).to(torch.int32)
            inputs = ([s.to(device) for s in scores_list], lengths.to(device), positions.to(device), seq.to(device),
                      table.to(device))
            results = {}
            for name, select in (("torch", torch_select), ("kernel", kernel_select)):
                torch._dynamo.reset()
                compiled = torch.compile(lambda *a, s=select: chain(s, *a), backend="hpu_backend", dynamic=False)
                results[name] = [o.cpu() for o in compiled(*inputs)]
                for _ in range(3):
                    compiled(*inputs)
                torch.hpu.synchronize()
                start = time.perf_counter()
                for _ in range(args.iters):
                    compiled(*inputs)
                torch.hpu.synchronize()
                us = (time.perf_counter() - start) * 1e6 / args.iters / args.layers
                print(f"rows {rows} length {length:5d} {name:6s} {us:8.1f} us a layer", flush=True)
                if args.trace:
                    activities = [torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.HPU]
                    with torch.profiler.profile(activities=activities) as profiler:
                        for _ in range(3):
                            compiled(*inputs)
                            torch.hpu.synchronize()
                    os.makedirs(args.trace, exist_ok=True)
                    profiler.export_chrome_trace(os.path.join(args.trace, f"qsa-{name}-{rows}-{length}.trace.json"))
            bad = []
            for layer, (ref, got) in enumerate(zip(results["torch"], results["kernel"])):
                for row in range(rows):
                    want = sorted(x for x in ref[row].tolist() if x >= 0)
                    have = [x for x in got[row].tolist() if x >= 0]
                    if len(set(have)) != len(have):
                        bad.append((layer, row, "duplicates"))
                    elif not args.ties and sorted(have) != want:
                        bad.append((layer, row, f"{len(have)} vs {len(want)} positions, "
                                                f"{len(set(have) ^ set(want))} differ"))
                    elif args.ties:
                        scores = scores_list[layer][row]
                        if layer:
                            scores = scores + 1.0
                        inverse = torch.argsort(table[row].long())
                        kept = {int(inverse[x]) // 4 for x in have} - {int(lengths[row])}
                        dropped = set(range(int(lengths[row]))) - kept
                        if len(have) != len(want) or (kept and dropped and
                                                      min(scores[list(kept)]) < max(scores[list(dropped)])):
                            bad.append((layer, row, "ties: wrong count or a dropped block outscores a kept one"))
            print(f"rows {rows} length {length:5d} check: {'OK' if not bad else bad[:3]}", flush=True)


if __name__ == "__main__":
    with torch.no_grad():
        main()
