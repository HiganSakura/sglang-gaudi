"""The dispatch predicates decide whether a fused kernel is VALID, not whether it is faster.

These run on CPU, which is the point of factoring them out: the decision is pure shape logic and
does not need HPU storage. Each predicate is tested at its boundary, because an off-by-one in a
validity guard silently takes the wrong branch rather than failing.

UNVERIFIED against a GPU: this checks the decision, not that the kernel agrees with the fallback.
"""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path.home() / "Dev/sglang-gaudi/python"))
import torch
from sglang.srt.hardware_backend.hpu.dsv4 import hpu_math as M

BF, F32 = torch.bfloat16, torch.float32

# --- decoder tail: width 5120, at most two rows ---------------------------------
assert M._tail_norm_predicate(BF, 2, 5120, 1)
assert M._tail_norm_predicate(BF, 2, 5120, 2)
assert not M._tail_norm_predicate(BF, 2, 5120, 3), "the tail kernel is B1/B2 only"
assert not M._tail_norm_predicate(BF, 2, 4096, 2), "width must be 5120"
assert not M._tail_norm_predicate(BF, 3, 5120, 2), "must be rank 2"
assert not M._tail_norm_predicate(F32, 2, 5120, 2), "must be BF16"
print("tail-norm predicate: accepts B1/B2 at width 5120, rejects B3, wrong width, rank and dtype")

# --- collapse + norm: four 5120-wide streams, <= 2 rows, FP32 weights -----------
ok = M._collapse_norm_predicate(BF, (2, 4, 5120), F32, (2, 4))
assert ok
assert not M._collapse_norm_predicate(BF, (3, 4, 5120), F32, (3, 4)), "at most two rows"
assert not M._collapse_norm_predicate(BF, (2, 4, 4096), F32, (2, 4)), "width must be 5120"
assert not M._collapse_norm_predicate(BF, (2, 5, 5120), F32, (2, 5)), "exactly four streams"
assert not M._collapse_norm_predicate(BF, (2, 4, 5120), BF, (2, 4)), "weights must be FP32"
assert not M._collapse_norm_predicate(BF, (2, 4, 5120), F32, (2, 5)), "weights must match streams"
print("collapse-norm predicate: requires four streams, two rows, FP32 weights of matching shape")

# --- KV codecs: BF16, rank >= 2, at most 8192 rows ------------------------------
assert M._kv_codec_predicate(BF, 2, 8192)
assert not M._kv_codec_predicate(BF, 2, 8193), "the 8192-row limit is inclusive"
assert not M._kv_codec_predicate(BF, 1, 4), "needs at least two dims"
assert not M._kv_codec_predicate(F32, 2, 4), "must be BF16"
print("kv-codec predicate: 8192 rows inclusive, rejects rank 1 and FP32")

# --- mHC collapse: four streams, 1..8192 tokens --------------------------------
assert M._mhc_collapse_predicate(BF, (1, 4, 5120))
assert not M._mhc_collapse_predicate(BF, (0, 4, 5120)), "zero tokens is not a batch"
assert not M._mhc_collapse_predicate(BF, (8193, 4, 5120)), "the token limit is inclusive"
print("mhc-collapse predicate: rejects an empty batch and 8193 tokens")

# --- mHC gates: specialised to 20 iterations, eps 1e-6, four copies ------------
assert M._mhc_gates_predicate(20, 1e-6, 4, 2, 24, 2048)
assert not M._mhc_gates_predicate(19, 1e-6, 4, 2, 24, 8), "iteration count is fixed"
assert not M._mhc_gates_predicate(20, 1e-5, 4, 2, 24, 8), "eps is fixed"
assert not M._mhc_gates_predicate(20, 1e-6, 3, 2, 24, 8), "four copies"
assert not M._mhc_gates_predicate(20, 1e-6, 4, 2, 16, 8), "projection width must be 24"
assert not M._mhc_gates_predicate(20, 1e-6, 4, 2, 24, 2049), "row limit is inclusive"
print("mhc-gates predicate: pins iterations, eps, copies, width and row limit")

# the predicates must agree with what the dispatch actually does on CPU: no HPU means the
# fallback, so a CPU call must never enter the fused branch regardless of shape
x = torch.randn(2, 5120, dtype=BF)
w = torch.randn(5120, dtype=BF)
out = M.final_rms_norm(x, w, 1e-6)
want = M.rms_norm(x, w, 1e-6)
assert torch.equal(out, want), "on CPU the fused branch must not be taken"
assert M._tail_norm_predicate(x.dtype, x.ndim, x.shape[-1], x.shape[0]), "the shape DOES qualify"
print("   on CPU a qualifying shape still takes the fallback, as it must")
print("\nHPU MATH PREDICATE TESTS PASSED")
