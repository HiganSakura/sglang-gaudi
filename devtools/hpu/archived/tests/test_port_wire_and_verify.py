import sys, pathlib
sys.path.insert(0, str(pathlib.Path.home() / "Dev/sglang-gaudi/python"))
import torch
from sglang.srt.hardware_backend.hpu.dsv4 import pp_wire as W
from sglang.srt.hardware_backend.hpu.dsv4 import verify_control as V

# --- pp_wire: BF16 hidden + FP32 pre_mix must survive the wire bit-exactly ---
torch.manual_seed(0)
hidden = torch.randn(3, W.HIDDEN_SLOTS, W.HIDDEN_WIDTH, dtype=torch.bfloat16)
# FP32 residuals that stress rounding: tiny, huge, negative, and subnormal-ish
pre = torch.tensor([[1e-38, -1e-7, 3.5, -12345.678]], dtype=torch.float32).repeat(3, 1)
wire = W.encode_pp_wire(hidden, pre)
assert wire.dtype == torch.bfloat16 and wire.shape == (3, W.WIRE_ELEMENTS), (wire.shape, wire.dtype)
back_hidden, back_pre = W.decode_pp_wire(wire)
assert torch.equal(back_hidden, hidden), "hidden states must survive exactly"
assert torch.equal(back_pre, pre), f"pre_mix must survive bit-exactly, got {back_pre[0]} vs {pre[0]}"
print("pp_wire OK: BF16 hidden exact, FP32 pre_mix bit-exact across the wire")

# a plain BF16 cast would have destroyed these; prove the wire is actually doing work
naive = pre.to(torch.bfloat16).to(torch.float32)
assert not torch.equal(naive, pre), "test is not exercising the encoding"
print(f"   (a plain BF16 cast would have given {naive[0].tolist()})")

# --- verify_control record wire: signed i32 through byte-valued BF16 ---
rec = torch.tensor([7, 3, 2, 1] + list(range(4, 10)) + [0, 0, 0, 0, 0] + [0], dtype=torch.int64)
enc = V.encode_record_wire(rec)
assert enc.dtype == torch.bfloat16 and enc.numel() == V.RECORD_SIZE * 4
assert int(enc.min()) >= 0 and int(enc.max()) <= 255, "wire elements must stay in [0,255] for exact sum"
dec = V.decode_record_wire(enc)
assert torch.equal(dec, rec), f"record round trip failed: {dec.tolist()} vs {rec.tolist()}"
print("verify_control record wire OK: signed int64 round-trips exactly, all lanes in [0,255]")

# negative fields must survive too
rec_neg = rec.clone(); rec_neg[1] = -5; rec_neg[5] = -1
assert torch.equal(V.decode_record_wire(V.encode_record_wire(rec_neg)), rec_neg)
print("   negative fields round-trip (sign reconstructed from the high byte)")

# --- validate_commit accepts a good record and rejects stale/bad ones ---
good = V.validate_commit(rec, torch.tensor(7, dtype=torch.int64), torch.tensor(6, dtype=torch.int64))
assert int(good[0]) == 3 and int(good[1]) == 2, good.tolist()
# validate_commit passes all six output slots through and reports output_count; the
# consumer slices by the count, exactly as VerifyRing.consume does.  A count is not a
# length, and padding it here would hide a mismatch rather than catch one.
assert good[2:].tolist() == [4, 5, 6, 7, 8, 9], good.tolist()
assert good[2:2 + int(good[1])].tolist() == [4, 5], "the meaningful prefix is the first output_count slots"
stale = V.validate_commit(rec, torch.tensor(8, dtype=torch.int64), torch.tensor(6, dtype=torch.int64))
assert int(stale[0]) == -1, "a stale generation must be rejected"
bad = rec.clone(); bad[V.STATUS] = 1
assert int(V.validate_commit(bad, torch.tensor(7, dtype=torch.int64), torch.tensor(6, dtype=torch.int64))[0]) == -1
print("validate_commit OK: good record passes, stale generation and nonzero status rejected")

# --- verify_control_from_target: the C6/C5 contract ---
# metadata: generation, count, proposal_count, remaining, start, limit, sample
md = torch.tensor([1, 3, 2, 100, 0, 1000, 1], dtype=torch.int64)
target = torch.tensor([10, 11, 12, 13, 14, 15], dtype=torch.int64)
proposed = torch.tensor([10, 11, 99, 13, 14], dtype=torch.int64)
t, out, committed, ocount, anchor, draft_enabled, status = V.verify_control_from_target(target, proposed, md)
assert int(status) == 0, f"valid input must not set status, got {int(status)}"
assert int(committed) == 3, f"two proposals matched, so 3 tokens commit, got {int(committed)}"
assert out.tolist()[:3] == [10, 11, 12] and out.tolist()[3:] == [-1, -1, -1], out.tolist()
assert int(anchor) == 12
print(f"verify_control OK: 2 matched proposals -> commit {int(committed)}, output {out.tolist()[:3]}, anchor {int(anchor)}")

# no proposals: commit the single target token
md0 = torch.tensor([1, 1, 0, 100, 0, 1000, 1], dtype=torch.int64)
_, out0, c0, oc0, a0, _, s0 = V.verify_control_from_target(target, proposed, md0)
assert int(s0) == 0 and int(c0) == 1 and int(oc0) == 1 and int(a0) == 10, (int(c0), int(oc0), int(a0))
print("   no-proposal case OK: commits the target token alone")

# invalid: proposal_count + 1 != count
badmd = torch.tensor([1, 5, 2, 100, 0, 1000, 1], dtype=torch.int64)
assert int(V.verify_control_from_target(target, proposed, badmd)[6]) == 1, "inconsistent counts must set status"
# invalid: generation 0
badmd2 = torch.tensor([0, 3, 2, 100, 0, 1000, 1], dtype=torch.int64)
assert int(V.verify_control_from_target(target, proposed, badmd2)[6]) == 1, "generation 0 must set status"
print("   invalid inputs set status rather than raising")
print("\nPORT WIRE + VERIFY CONTROL TESTS PASSED")
