"""The expert host tier is a persistent mapping that can be locked, not a read per page.

The plan asks for the artifact itself to be the RAM tier and measures what a lock is worth (9 GB/s pageable against 24 GB/s
pinned, EXPERT_RESIDENCY_PLAN.md section 3).  ``read_tensor`` opened, seeked and read per page; ``MappedShards`` maps once,
returns zero-copy views, and locks the expert ranges - so this pins the mapping's *behaviour*: the bytes match, repeated reads
agree, and the lock report is honest about what it got.
"""

import json
import pathlib
import struct
import tempfile

import numpy as np

from sglang.srt.hardware_backend.hpu.dsv4.prepared_load import MappedShards, read_tensor


def _write(path, tensors):
    header, payload = {}, b""
    for name, array in tensors.items():
        raw = array.tobytes()
        header[name] = {
            "dtype": "I16",
            "shape": list(array.shape),
            "data_offsets": [len(payload), len(payload) + len(raw)],
        }
        payload += raw
    blob = json.dumps(header).encode()
    pathlib.Path(path).write_bytes(struct.pack("<Q", len(blob)) + blob + payload)


def test_a_mapped_tensor_equals_the_read_one():
    with tempfile.TemporaryDirectory() as directory:
        shard = f"{directory}/pp0-tp0.safetensors"
        wanted = {
            "layers.0.ffn.experts.0.w1.weight": np.arange(64, dtype=np.int16).reshape(4, 16),
            "layers.0.ffn.experts.0.w2.weight": np.arange(32, dtype=np.int16).reshape(2, 16),
        }
        _write(shard, wanted)
        index = {name: "pp0-tp0.safetensors" for name in wanted}
        mapped = MappedShards(directory, index)

        for name, array in wanted.items():
            assert np.array_equal(mapped(name), read_tensor(shard, name)), name
            assert np.array_equal(mapped(name), array), name


def test_repeated_reads_are_the_same_mapping():
    with tempfile.TemporaryDirectory() as directory:
        shard = f"{directory}/pp0-tp0.safetensors"
        _write(shard, {"layers.0.ffn.experts.0.w1.weight": np.arange(64, dtype=np.int16).reshape(4, 16)})
        index = {"layers.0.ffn.experts.0.w1.weight": "pp0-tp0.safetensors"}
        mapped = MappedShards(directory, index)
        first, second = mapped("layers.0.ffn.experts.0.w1.weight"), mapped("layers.0.ffn.experts.0.w1.weight")
        # One mapping, not a copy per call: both reads are views of the same bytes, and they are read-only.
        assert first.ctypes.data == second.ctypes.data, "two reads of one tensor must share the mapping"
        assert not first.flags.writeable, "the mapping is read-only"
        assert len(mapped._maps) == 1


def test_pin_reports_what_it_mapped_and_does_not_raise_when_refused():
    with tempfile.TemporaryDirectory() as directory:
        shard = f"{directory}/pp0-tp0.safetensors"
        _write(shard, {"layers.0.ffn.experts.0.w1.weight": np.zeros((4, 16), dtype=np.int16)})
        index = {"layers.0.ffn.experts.0.w1.weight": "pp0-tp0.safetensors"}
        mapped = MappedShards(directory, index)
        mapped("layers.0.ffn.experts.0.w1.weight")
        pinned, mapped_bytes = mapped.pin(["layers.0.ffn.experts.0.w1.weight", "layers.0.ffn.experts.9.missing"])
        assert mapped_bytes >= 4 * 16 * 2, mapped_bytes
        assert 0 <= pinned <= mapped_bytes, (pinned, mapped_bytes)


if __name__ == "__main__":
    test_a_mapped_tensor_equals_the_read_one()
    test_repeated_reads_are_the_same_mapping()
    test_pin_reports_what_it_mapped_and_does_not_raise_when_refused()
    print("test mapped host tier: 3 passed")
