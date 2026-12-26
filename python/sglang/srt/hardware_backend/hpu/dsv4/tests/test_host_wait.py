"""The decode step's in-graph wait for the host, end to end on one card, with the checkpoint's experts.

A compiled step publishes two layers' MoE rows (``custom_deepseek_v41_host_publish_gaudi2``), the native server
(``_native_moe.MissServer``) computes the routed experts outside the card's window with the lane, and the wait
(``custom_deepseek_v41_host_wait_rows_bf16_gaudi2``) adds them to the card's rows. The result must be the card's rows
plus the lane's answer for the same misses, every step. Skips without a card, the native libraries or the checkpoint.

usage: SGLANG_HPU_DSV4_NATIVE_LIBRARY_DIR=<dir> PT_HPU_LAZY_MODE=0 python test_host_wait.py
"""

import os

CHECKPOINT = os.environ.get("DSV41_RAW_MODEL", "/data/DeepSeek-v4.1-Flash-1017")
LAYERS = (3, 5)
WINDOW = 47  # the card holds experts 0..46 of every layer
HIDDEN = 5120
MAILBOX_WORDS = 896 + 64 * HIDDEN // 2 + 64 + 64 * 64
# Each row routes to three held and three missed experts.
IDS = ((3, 100, 7, 250, 46, 383), (200, 1, 47, 300, 12, 45), (380, 381, 382, 0, 2, 4))


def _expected(lane, layer: int, ids, weights, x, card):
    import numpy as np
    import torch

    misses = [(row, int(e), float(weights[row, k])) for row in range(len(ids)) for k, e in enumerate(ids[row]) if e >= WINDOW]
    rows, experts, values = (list(column) for column in zip(*misses))
    host = lane.compute(layer, rows, experts, values, x.float().cpu().numpy())
    return card.cpu() + torch.from_numpy(np.ascontiguousarray(host)).to(torch.bfloat16)


def test_host_wait_matches_the_lane():
    try:
        from sglang.srt.hardware_backend.hpu import native
        from sglang.srt.hardware_backend.hpu._native_moe import ExpertLane, MissServer
    except ImportError as error:
        print(f"skip: {error}")
        return
    if not os.path.exists(os.path.join(CHECKPOINT, "model.safetensors.index.json")):
        print(f"skip: no checkpoint at {CHECKPOINT}")
        return
    native.load()
    import torch
    import habana_frameworks.torch  # noqa: F401

    device = torch.device("hpu")
    ops = torch.ops.custom_op
    doorbells = torch.zeros((len(LAYERS), 64), dtype=torch.int32, device=device)
    mailboxes = [torch.zeros(MAILBOX_WORDS, dtype=torch.int32, device=device) for _ in LAYERS]
    flags = [torch.zeros(64, dtype=torch.int32, device=device) for _ in LAYERS]
    answers = [torch.zeros((64, HIDDEN), dtype=torch.bfloat16, device=device) for _ in LAYERS]
    table = [expert if expert < WINDOW else -1 for expert in range(384)]
    lane = ExpertLane(CHECKPOINT, 32)
    endpoints = [
        (layer, ops.dsv41_fixed_address(mailbox), ops.dsv41_fixed_address(answer), ops.dsv41_fixed_address(flag), table)
        for layer, mailbox, answer, flag in zip(LAYERS, mailboxes, answers, flags)
    ]
    server = MissServer(lane, 0, ops.dsv41_fixed_address(doorbells), endpoints, 6)

    placement = torch.tensor(table, dtype=torch.int32, device=device)

    def step(ids, weights, x, card):
        outputs = []
        for index in range(len(LAYERS)):
            token = ops.custom_deepseek_v41_host_publish_gaudi2(mailboxes[index], flags[index], ids, weights, x, placement)
            token = ops.custom_deepseek_v41_host_ring_gaudi2(token, doorbells[index])
            rows = answers[index][: x.shape[0]]
            outputs.append(ops.custom_deepseek_v41_host_wait_rows_bf16_gaudi2(flags[index], token, rows, card))
        return outputs

    compiled = torch.compile(step, backend="hpu_backend")
    generator = torch.Generator().manual_seed(0)
    worst = 0.0
    # Tiles with misses and tiles the card holds whole, interleaved: a held tile publishes nothing and its wait passes
    # the card's rows through, and the next tile with misses is answered under the next sequence.
    skipped = 0
    for rows, held in ((1, False), (3, False), (1, True), (3, False), (3, True), (3, True), (1, False)):
        listed = [[e % WINDOW for e in row] for row in IDS[:rows]] if held else IDS[:rows]
        ids = torch.tensor(listed, dtype=torch.int32)
        weights = torch.rand((rows, 6), generator=generator)
        x = torch.randn((rows, HIDDEN), generator=generator).to(torch.bfloat16)
        card = torch.randn((rows, HIDDEN), generator=generator).to(torch.bfloat16)
        got = compiled(ids.to(device), weights.to(device), x.to(device), card.to(device))
        if held:
            skipped += 1
            for index, layer in enumerate(LAYERS):
                assert torch.equal(got[index].cpu(), card), f"layer {layer}: a held tile did not pass the card's rows through"
            continue
        for index, layer in enumerate(LAYERS):
            want = _expected(lane, layer, ids.tolist(), weights, x, card).float()
            difference = (got[index].cpu().float() - want).abs()
            scale = want.abs().max().item()
            if not torch.isfinite(got[index].cpu().float()).all():
                server.stats()  # raises with the server's own error if it failed
                raise AssertionError(f"layer {layer}: the wait timed out (NaN rows), the server alive")
            worst = max(worst, difference.max().item() / scale)
            assert difference.max().item() <= 2e-2 * scale, f"layer {layer}, {rows} rows: off by {difference.max()}"
    answers_count, misses, _dropped, _dropped_weight, _routed_weight, answer_seconds, lane_seconds = server.stats()
    server.stop()
    print(
        f"host wait equals card + lane: worst relative difference {worst:.2e}; {skipped} held tiles passed through; "
        f"{answers_count} answers, "
        f"{misses} misses, {answer_seconds / answers_count * 1e3:.3f} ms an answer ({lane_seconds / answers_count * 1e3:.3f} in the lane)"
    )


if __name__ == "__main__":
    test_host_wait_matches_the_lane()
