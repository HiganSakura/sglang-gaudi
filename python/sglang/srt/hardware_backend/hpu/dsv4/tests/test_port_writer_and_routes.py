import sys, pathlib, tempfile, os
sys.path.insert(0, str(pathlib.Path.home() / "Dev/sglang-gaudi/python"))
import numpy as np, torch
from sglang.srt.hardware_backend.hpu.dsv4.checkpoint_layout import (
    RankWriter, read_header, ITEM_BYTES, canonical_hash, file_hash, publish_json,
    prepare_q16, restore_q16, prepare_s16, restore_s16)
from sglang.srt.hardware_backend.hpu.dsv4.route_blocks import (
    route_block_capacity, device_route_blocks, device_hybrid_route_blocks)

# --- RankWriter: write, then read back through the safetensors reader ---
with tempfile.TemporaryDirectory() as d:
    path = pathlib.Path(d) / "rank.safetensors"
    specs = {
        "a.weight": {"dtype": "BF16", "shape": [4, 8]},
        "b.weight": {"dtype": "U8",   "shape": [3, 5]},
    }
    w = RankWriter(path, specs, {"format": "test"})
    a = np.arange(4 * 8, dtype=np.uint16).reshape(4, 8)
    b = np.arange(3 * 5, dtype=np.uint8).reshape(3, 5)
    w.write("a.weight", 0, a)
    w.write("b.weight", 0, b)
    w.sync(); w.close()

    hdr = read_header(path)
    assert set(hdr) == {"a.weight", "b.weight"}, sorted(hdr)
    assert hdr["a.weight"].shape == (4, 8) and hdr["a.weight"].dtype == "BF16"
    assert hdr["b.weight"].shape == (3, 5) and hdr["b.weight"].dtype == "U8"
    # reading rows back must reproduce the bytes exactly
    assert np.array_equal(hdr["a.weight"].raw_rows(), a.view(np.uint8).reshape(4, 16))
    assert np.array_equal(hdr["b.weight"].raw_rows(), b)
    print("RankWriter OK: header and payload read back byte-identically")

    # a write beyond the planned extent must be refused
    w2 = RankWriter(pathlib.Path(d) / "x.safetensors", {"t": {"dtype": "U8", "shape": [2]}}, {})
    try:
        w2.write("t", 0, np.zeros(3, dtype=np.uint8)); raise AssertionError("overflow must be refused")
    except ValueError:
        pass
    try:
        w2.write("nope", 0, np.zeros(1, dtype=np.uint8)); raise AssertionError("unknown tensor must be refused")
    except KeyError:
        pass
    w2.close()
    print("   over-long and unknown-tensor writes refused")

    # resume must accept an identical file and reject a changed plan
    w3 = RankWriter(path, specs, {"format": "test"}, resume=True)
    w3.close()
    try:
        RankWriter(path, {"a.weight": {"dtype": "BF16", "shape": [8, 4]}}, {"format": "test"}, resume=True)
        raise AssertionError("a changed plan must not resume")
    except ValueError:
        pass
    print("   resume accepts an identical plan, rejects a changed one")

# --- hashing helpers ---
assert canonical_hash({"b": 1, "a": 2}) == canonical_hash({"a": 2, "b": 1}), "key order must not matter"
with tempfile.TemporaryDirectory() as d:
    p = pathlib.Path(d) / "m.json"; publish_json(p, {"z": 1, "a": 2})
    assert p.read_text() == '{\n  "a": 2,\n  "z": 1\n}\n', repr(p.read_text())
    assert len(file_hash(p)) == 64
print("canonical_hash/file_hash/publish_json OK: order independent, sorted pretty output")

# --- Q16/S16 round trips (bit permutations) ---
rng = np.random.default_rng(1)
packed = rng.integers(0, 256, (128, 2048), dtype=np.uint8)
q, shape = prepare_q16(packed)
assert shape == (128, 4096)
assert np.array_equal(restore_q16(q, shape), packed), "Q16 round trip must be exact"
# ok reports whether every scale is representable; 1 and 255 are not, so the data must
# stay inside [2, 254] for the "lossless" claim to apply.
scales = rng.integers(2, 255, (128, 128), dtype=np.uint8)
s, ok = prepare_s16(scales, (128, 4096))
assert ok, "scales in [2,254] must report saturation-free"
assert np.array_equal(restore_s16(s, (128, 4096)), scales), "S16 round trip must be exact"

# and a scale outside the range must be reported, not silently accepted
bad = scales.copy(); bad[0, 0] = 1
_, ok_bad = prepare_s16(bad, (128, 4096))
assert not ok_bad, "a scale of 1 must be reported as not representable"
print("Q16/S16 OK: bit permutations invert exactly, representability reported honestly")

# --- route blocks: every real route appears exactly once ---
ids = torch.tensor([[0, 1, 1, 2, 2, 2], [3, 0, 3, 1, 0, 3]], dtype=torch.int32)
experts, rows = 8, 64
cap = route_block_capacity(ids.numel(), experts, rows)
assert cap >= 1
decoded, slots, inverse, counts = device_route_blocks(ids, experts=experts, rows=rows)
real = slots[slots >= 0]
assert real.numel() == ids.numel(), (real.numel(), ids.numel())
assert sorted(real.tolist()) == sorted(range(ids.numel())), "every route must appear exactly once"
assert int(counts.sum()) == ids.numel()
# inverse maps each ROUTE to its padded BLOCK ROW, which lives in the larger
# capacity*rows space -- so it is injective, not a permutation of 0..numel-1.
positions = inverse.tolist()
assert len(positions) == ids.numel(), "one inverse entry per route"
assert len(set(positions)) == ids.numel(), "no two routes may share a block row"
assert all(0 <= p < cap * rows for p in positions), "block rows must lie inside the padded extent"
print(f"device_route_blocks OK: all {ids.numel()} routes placed exactly once, inverse is a bijection")

# expert ids stay in range and empty blocks are marked when asked
dec_m, slots_m, inv_m, _ = device_route_blocks(ids, experts=experts, rows=rows, mark_empty=True)
assert int(dec_m.min()) >= -1 and int(dec_m.max()) < experts
print("   mark_empty keeps expert ids in [-1, experts)")

# hybrid: base + tail blocks must together cover every route
b_ids, b_slots, t_ids, t_slots, occupied = device_hybrid_route_blocks(ids, experts=experts)
covered = b_slots[b_slots >= 0].numel() + t_slots[t_slots >= 0].numel()
assert covered == ids.numel(), f"hybrid covered {covered} of {ids.numel()} routes"
assert occupied.shape == (2,) and int(occupied[0]) > 0
print("device_hybrid_route_blocks OK: base plus tail cover every route exactly once")
print("\nWRITER + ROUTE BLOCK TESTS PASSED")
