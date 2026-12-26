"""prepared_shards: read and verify a prepared V4.1 N256 directory.

The CPU half runs anywhere and covers the parsing and refusal paths.  The device half runs only
where a prepared directory exists, and its whole value is that it validates a real 311 GB artefact
rather than a fixture - so it skips loudly instead of passing vacuously.
"""
import os
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path.home() / "Dev/sglang-gaudi/python"))

from sglang.srt.hardware_backend.hpu.dsv4.prepared_shards import (
    PreparedShardError,
    _RANK_NAME,
    open_prepared,
    verify_against_plan,
)

# -- parsing, anywhere ------------------------------------------------------------------------
assert _RANK_NAME.match("pp0-tp1").groups() == ("0", "1")
assert _RANK_NAME.match("pp1-tp0").groups() == ("1", "0")
for bad in ("pp0-tpX", "0-0", "pp-tp", "pp0tp0", ""):
    assert _RANK_NAME.match(bad) is None, f"{bad!r} must not parse as a rank name"
print("rank names parse as pp<P>-tp<T> and nothing else")

# -- refusals, anywhere -----------------------------------------------------------------------
missing = pathlib.Path("/nonexistent-prepared-dir")
try:
    open_prepared(missing)
    raise AssertionError("a directory with no manifest must be refused")
except PreparedShardError as error:
    assert "no manifest.json" in str(error), error
print("a directory without a manifest is refused")

# -- the real artefact, where it exists -------------------------------------------------------
REAL = pathlib.Path("/var/lib/vllm/models/prepared")
if not REAL.is_dir():
    print(f"\nSKIP  no prepared directory at {REAL} - the loader is unverified against real weights")
    print("\nPREPARED SHARDS TESTS PASSED (parsing only)")
    raise SystemExit(0)

d = open_prepared(REAL, verify=True, deep_hash=False)
assert d.pipeline_parallel_size == 2, d.pipeline_parallel_size
assert sorted(d.ranks) == ["pp0-tp0", "pp0-tp1", "pp1-tp0", "pp1-tp1"], sorted(d.ranks)
assert sorted(d.sidecars) == ["attention_dense_fp8", "engram_fp8", "wo_a_fp8"], sorted(d.sidecars)
print(f"pp={d.pipeline_parallel_size}, four ranks, three sidecars, format {d.format_version}")

total = 0
for name in sorted(d.ranks):
    shard = d.ranks[name]
    total += shard.declared_bytes
    # A rank file that does not fit one Gaudi2 cannot serve, which is the reason this directory
    # matters at all.
    assert shard.declared_bytes < 96 * 2**30, f"{name} is {shard.declared_bytes/2**30:.1f} GiB"
print(f"total {total/2**30:.0f} GiB across four ranks, every one inside a 96 GiB device")

from sglang.srt.hardware_backend.hpu.dsv4.prepared_shards import describe_tensors

def names_of(rank: str):
    return describe_tensors(d.ranks[rank])

names = describe_tensors(d.rank_for(0, 0))
assert len(names) == d.ranks["pp0-tp0"].declared_tensors, len(names)
quantized = [n for n in names if n.endswith(("_q16", "_s16"))]
assert quantized, "a prepared rank must carry quantized expert blocks"
# The naming claim this loader rests on: prepared tensors are HF-named, so no translation table.
assert any(n.endswith(".weight") and "_q16" not in n for n in names), "no ordinary HF weights"
assert any(n.startswith("layers.0.ffn.experts.") for n in names), "expert blocks are not layer-named"
print(f"{len(names)} tensors verified; {len(quantized)} quantized expert tensors; names are HF-style")

# The plan is the authoritative statement of what these files contain.  Verifying against it is
# stronger than anything inferable from names or byte counts, because it declares the prepared
# shape AND the original source geometry per tensor.
verify_against_plan(d)
print(f"every rank file matches preparation-plan.json in dtype and shape "
      f"(topology TP{d.tensor_parallel_size} x PP{len(d.pp_layer_ranges)}, "
      f"layout v{d.prepared_layout_version})")

spec = d.specs["pp0-tp0"]["layers.0.ffn.experts.w13_q16"]
assert spec.original_shape == (384, 2304, 5120), spec.original_shape
assert spec.source_pattern == "layers.0.ffn.experts.{expert}.{projection}.{kind}", spec.source_pattern
print(f"the plan declares expert w13 as {spec.original_shape} from {spec.source_pattern}")

# -- the naming contract, against the HF checkpoint the current path loads ----------------
# This is the load-bearing claim of the whole prepared-shard approach: the shards are HF-named, so
# a loader needs no translation table.  Checked as set containment against the real index, not by
# eyeballing a sample of names.
HF_INDEX = pathlib.Path("/data/DeepSeek-V4.1-Flash/model.safetensors.index.json")
if not HF_INDEX.is_file():
    print("\nSKIP  no HF index at /data - the naming contract is unverified")
    print("\nPREPARED SHARDS TESTS PASSED (parsing + artefact only)")
    raise SystemExit(0)

import json as _json
hf_names = set(_json.loads(HF_INDEX.read_text())["weight_map"])
prepared_union: set[str] = set()
for name in sorted(d.ranks):
    prepared_union |= set(describe_tensors(d.ranks[name]))

# The quantized expert blocks are the prepared form of the HF expert weights, so their names are
# expected to be new.  Everything else must already exist under the same name.
QUANTIZED = ("_q16", "_s16", "_fp8_channel")
extra = sorted(n for n in prepared_union - hf_names if not n.endswith(QUANTIZED))
print(f"prepared {len(prepared_union)} tensors; {len(prepared_union - hf_names)} differ from HF")
print(f"  {len(prepared_union - hf_names) - len(extra)} explained by the quantized suffix")

# mtp.embed.weight is the one genuine exception, and it is recorded rather than tolerated
# silently: the multi-token-prediction head is not in the HF index under that name.
assert extra == ["mtp.embed.weight"], (
    f"unexpected names with no HF counterpart: {extra[:6]} - the naming contract changed"
)
print("  the single exception is mtp.embed.weight, the MTP head's embedding")

# -- the pipeline split, checked against the layers each rank file actually holds -----------
# A loader that read the wrong rank file would produce a model missing 20 layers or holding 40,
# so the split is worth asserting from the artefact rather than trusting the plan alone.
import re as _re

ranges = d.pp_layer_ranges
assert len(ranges) == d.pipeline_parallel_size, (ranges, d.pipeline_parallel_size)
for name in sorted(d.ranks):
    layers = sorted({int(m.group(1)) for k in names_of(name) if (m := _re.match(r"layers\.(\d+)\.", k))})
    lo, hi = ranges[d.ranks[name].pp_rank]
    outside = [layer for layer in layers if not lo <= layer < hi]
    assert not outside, f"{name} holds layers outside its own stage {lo}..{hi}: {outside[:4]}"
    assert layers == list(range(lo, hi)), f"{name} is missing layers in {lo}..{hi}"
print(f"every rank holds exactly its stage's layers from pp_layer_ranges={list(ranges)}")

# -- the per-expert conversion, against fp8.py's own declared input contract ----------------
# fp8.py asserts `scale.size(1) == in_dim // 32` and takes the weight as [out, in/2].  The plan
# declares the expert geometry, so both are checked against declarations rather than against each
# other.
from sglang.srt.hardware_backend.hpu.dsv4.expert_n256 import expert_fp4_pair

import json as _json
import struct as _struct

_spec = d.specs["pp0-tp0"]["layers.0.ffn.experts.w13_q16"]
assert _spec.original_shape is not None, "the plan must declare the source expert geometry"
_n_experts, _out, _in = _spec.original_shape
assert (_n_experts, _out, _in) == (384, 2304, 5120), _spec.original_shape

_fh = open(d.ranks["pp0-tp0"].path, "rb")
_len = _struct.unpack("<Q", _fh.read(8))[0]
_hdr = _json.loads(_fh.read(_len))
_hdr.pop("__metadata__", None)
_base = 8 + _len


def _raw(tensor: str) -> bytes:
    _e = _hdr[tensor]
    _b, _en = _e["data_offsets"]
    _fh.seek(_base + _b)
    return _fh.read(_en - _b)


import numpy as _np

_q = _np.frombuffer(_raw("layers.0.ffn.experts.w13_q16"), dtype="<i2").reshape(_spec.shape)
_spec_s = d.specs["pp0-tp0"]["layers.0.ffn.experts.w13_s16"]
_s = _np.frombuffer(_raw("layers.0.ffn.experts.w13_s16"), dtype="<i2").reshape(_spec_s.shape)
_weight, _scale = expert_fp4_pair(_q[0], _s[0], _out, _in)
_fh.close()

assert _weight.dtype == _np.uint8 and _weight.shape == (_out, _in // 2), (_weight.dtype, _weight.shape)
assert _scale.dtype == _np.uint8 and _scale.shape == (_out, _in // 32), (_scale.dtype, _scale.shape)
# fp8.py's assertion, checked as an assertion rather than as a comment.
assert _scale.shape[1] == (_weight.shape[1] * 2) // 32
print(f"expert converts to weight {_weight.shape} uint8 + scale {_scale.shape} E8M0, "
      f"matching fp8.py's declared contract")

# The geometry must come from the plan, not be invented: a wrong out_dim has to raise.
try:
    expert_fp4_pair(_q[0], _s[0], _out * 2, _in)
    raise AssertionError("a wrong out_dim must be refused, not reshaped into a plausible array")
except ValueError:
    pass
print("a geometry that disagrees with the declared expert shape is refused")

# A rank the manifest does not declare must be refused by name, not by KeyError.
try:
    d.rank_for(0, 7)
    raise AssertionError("rank_for must refuse an undeclared rank")
except PreparedShardError as error:
    assert "pp0-tp7" in str(error), error
print("an undeclared rank is refused by name")

print("\nPREPARED SHARDS TESTS PASSED")


def _layout_version_guard() -> None:
    """A directory whose layout version differs must be refused, not read as the current one."""
    import dataclasses
    from sglang.srt.hardware_backend.hpu.dsv4.prepared_shards import (
        SUPPORTED_PREPARED_LAYOUT_VERSION,
        verify_against_plan,
    )

    directory = open_prepared(REAL, verify=False)
    assert directory.prepared_layout_version == SUPPORTED_PREPARED_LAYOUT_VERSION, (
        directory.prepared_layout_version
    )
    verify_against_plan(directory)
    print(f"layout version {directory.prepared_layout_version} accepted")

    for bad in (SUPPORTED_PREPARED_LAYOUT_VERSION + 1, 0, 99):
        forged = dataclasses.replace(directory, prepared_layout_version=bad)
        try:
            verify_against_plan(forged)
            raise AssertionError(f"layout version {bad} must be refused")
        except PreparedShardError:
            pass
    print("a layout version this module does not read is refused")


_layout_version_guard()
