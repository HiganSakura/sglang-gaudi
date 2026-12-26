"""The exchange a DP-attention + expert-parallel layer costs on 8 Gaudi cards.

usage: python -m torch.distributed.run --nproc_per_node 8 devtools/hpu/bench_dep_exchange.py

Each card runs attention for its own `rows` tokens; around the MoE the cards gather every card's rows (all-gather) and
hand each card back its rows' summed expert output (reduce-scatter).  A decode token crosses 40 layers, so the token pays
40 of these pairs.  Also timed: `all_to_all_single` of the same rows, the dispatch form that sends a row only where its
experts live.  Eager collectives, so an upper bound on what a captured step would pay.  The old two-card figure this
replaces is ~30 us a round (SERVING_PERFORMANCE.md 519 in the log at fdc29d01c6).
"""

import os
import time

os.environ.setdefault("PT_HPU_LAZY_MODE", "0")

import habana_frameworks.torch.core  # noqa: F401,E402  registers the hpu device
import habana_frameworks.torch.distributed.hccl  # noqa: F401,E402  registers the hccl backend
import torch  # noqa: E402
import torch.distributed as dist  # noqa: E402

HIDDEN = 5120
LAYERS = 40


def timed(body, repeats: int) -> float:
    for _ in range(3):
        body()
    torch.hpu.synchronize()
    dist.barrier()
    start = time.perf_counter()
    for _ in range(repeats):
        body()
    torch.hpu.synchronize()
    return (time.perf_counter() - start) / repeats


def main() -> None:
    dist.init_process_group("hccl")
    rank, world = dist.get_rank(), dist.get_world_size()
    torch.hpu.set_device(int(os.environ.get("LOCAL_RANK", "0")))
    for rows in (1, 4, 16):
        mine = torch.randn(rows, HIDDEN, dtype=torch.bfloat16, device="hpu")
        gathered = torch.empty(world * rows, HIDDEN, dtype=torch.bfloat16, device="hpu")
        back = torch.empty(rows, HIDDEN, dtype=torch.bfloat16, device="hpu")
        shuffled = torch.empty(world * rows, HIDDEN, dtype=torch.bfloat16, device="hpu")
        sent = torch.randn(world * rows, HIDDEN, dtype=torch.bfloat16, device="hpu")

        def layer_pair():
            dist.all_gather_into_tensor(gathered, mine)
            dist.reduce_scatter_tensor(back, gathered)

        def token_pairs():
            for _ in range(LAYERS):
                layer_pair()

        def token_all_to_all():
            for _ in range(LAYERS):
                dist.all_to_all_single(shuffled, sent)
                dist.all_to_all_single(sent, shuffled)

        token = timed(token_pairs, 5)
        a2a = timed(token_all_to_all, 5)
        if rank == 0:
            print(
                f"{world} cards, {rows:2d} rows a card: gather + reduce-scatter {token * 1e3 / LAYERS:.3f} ms a layer, "
                f"{token * 1e3:.2f} ms a token (40 layers); all-to-all pair {a2a * 1e3 / LAYERS:.3f} ms a layer, "
                f"{a2a * 1e3:.2f} ms a token",
                flush=True,
            )
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
