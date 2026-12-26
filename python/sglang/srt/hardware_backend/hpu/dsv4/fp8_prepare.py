"""Routed-expert FP8 preparation: layer selection, channel scales, bounded reads.

Ported from 1Cat-vLLM-Gaudi ``vllm_gaudi/ops/deepseek_v41_fp8.py``:
``precision_config``, ``channel_scales``, ``read_expert``.  The sidecar class in that
module is not ported (it validates their checkpoint layout).

**`channel_scales` is the interesting one**, and it does something a naive
implementation gets wrong: it derives a per-channel power-of-two scale **without
unpacking the weights**, straight from the Q16 nibbles and S16 scales.

* **the E2M1 maximum is taken as raw nibbles**, `(raw & 7)` and `(raw >> 4) & 7`, over
  each 128-element block — so the max comes from the packed encoding rather than from a
  float decode that would have to round first.
* **`ceil(log2(E2M1[code] / 240))` is a lookup, not a computation.** The
  `[-32000, -8, -7, -7, -6, -6, -5, -5]` table is exact for all eight E2M1 magnitudes,
  with `-32000` as a sentinel for zero so a zero group can never set a row range. Doing
  this with `np.log2` and `np.ceil` would be off by one at the boundary values — the same
  class of error `woa_fp8.covering_scale` avoids by not using `log2`.
* **zero rows are pinned to exponent 0 explicitly**, not left to fall out of a maximum
  over an empty set.
* **it refuses rather than saturating** when the exponent leaves the normal BF16 range, or
  when a non-zero group's `code - exponent` delta falls below `-5` — because the base-LUT
  decoder cannot represent that subnormal range. Both are correctness refusals, not
  defensive ones.

It also returns a **measured** record: exponent bounds, the smallest non-zero scale delta,
the zero-row count, and a temporary-allocation bound that counts source storage plus every
simultaneously live NumPy temporary.

`read_expert` keeps only one bounded expert read in DRAM and calls `posix_fadvise(...,
DONTNEED)` after it, so a sequential preparation pass does not fill the page cache with
weights it will not read again.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np

_BACKBONE_LAYERS = 40
_MAX_EXPERT_BYTES = 64 * 2**20
# Exact ceil(log2(E2M1[code] / 240)) for the eight magnitudes; -32000 is the zero
# sentinel so a zero group never sets a row's range.
_E2M1_OFFSETS = np.array([-32000, -8, -7, -7, -6, -6, -5, -5], dtype=np.int16)


def precision_config(path) -> dict:
    """Validate the routed-expert layer selection for FP8."""
    config = {
        "version": 1,
        "routed_experts": list(range(_BACKBONE_LAYERS)),
        "attention": [],
        "shared_experts": [],
        "mhc": [],
    }
    if path:
        config = json.loads(Path(path).read_text())
    if set(config) != {
        "version",
        "routed_experts",
        "attention",
        "shared_experts",
        "mhc",
    } or config["version"] != 1:
        raise ValueError("Unknown V4.1 FP8 precision configuration")
    if any(config[name] for name in ("attention", "shared_experts", "mhc")):
        raise ValueError("This V4.1 FP8 candidate implements routed experts only")
    layers = config["routed_experts"]
    if not isinstance(layers, list) or any(
        type(layer) is not int or not 0 <= layer < _BACKBONE_LAYERS for layer in layers
    ):
        raise ValueError("Invalid V4.1 FP8 expert layer selection")
    if len(set(layers)) != len(layers):
        raise ValueError("Repeated V4.1 FP8 expert layer selection")
    return dict(config, routed_experts=sorted(layers))


def channel_scales(q16, s16):
    """Return ``[N/128,128]`` raw BF16 powers, without unpacking full weights."""
    if (
        q16.dtype != np.dtype("<i2")
        or s16.dtype != np.dtype("<u2")
        or q16.ndim != 2
        or s16.ndim != 2
        or q16.shape[0] != s16.shape[0]
        or q16.shape[1] % 4096
        or q16.shape[1] != s16.shape[1] * 8
    ):
        raise ValueError(
            "FP8 channel preparation requires one K128 Q16/S16 expert"
        )
    blocks, stream = q16.shape
    groups = stream // 1024
    codes = (s16.reshape(blocks, groups, 128) >> 7).astype(np.int16)
    if not ((codes >= 2) & (codes <= 254)).all():
        raise ValueError(
            "FP8 preparation requires finite normal E8M0 source encodings"
        )
    raw = q16.view(np.uint8).reshape(blocks, groups, 16, 128)
    maximum = np.maximum((raw & 7).max(2), ((raw >> 4) & 7).max(2))
    # ceil(log2(E2M1[code] / 240)), exactly.  Zero groups never set a row range.
    exponent = (codes - 127 + _E2M1_OFFSETS[maximum]).max(1)
    nonzero = maximum != 0
    exponent[np.all(~nonzero, axis=1)] = 0
    if not ((exponent >= -126) & (exponent <= 127)).all():
        raise ValueError("FP8 channel scale exceeds normal BF16 power-of-two storage")
    delta = codes - 127 - exponent[:, None, :]
    if ((delta < -5) & nonzero).any():
        raise ValueError(
            "FP8 base-LUT decoder cannot represent this row's subnormal range"
        )
    bits = np.ascontiguousarray(((exponent + 127) << 7).astype("<u2"))
    # Conservative bound includes source storage and all simultaneously live NumPy
    # temporaries, allowing a second packed-byte expression allocation.
    temporary = q16.nbytes * 4 + s16.nbytes * 8 + bits.nbytes * 8
    return bits, {
        "minimum_channel_exponent": int(exponent.min()),
        "maximum_channel_exponent": int(exponent.max()),
        "minimum_nonzero_scale_delta": (
            int(delta[nonzero].min()) if nonzero.any() else None
        ),
        "zero_rows": int(np.all(~nonzero, axis=1).sum()),
        "temporary_upper_bound_bytes": temporary,
    }


def read_expert(source, expert: int):
    """Keep only this bounded read in DRAM; do not populate a full weight mmap."""
    count = source.nbytes // source.shape[0]
    if count > _MAX_EXPERT_BYTES or not 0 <= expert < source.shape[0]:
        raise ValueError(
            "FP8 preparation source read exceeds its bounded expert contract"
        )
    with source.file.open("rb") as stream:
        offset = source.offset + expert * count
        stream.seek(offset)
        raw = bytearray(stream.read(count))
        if len(raw) != count:
            raise ValueError("Truncated prepared FP8 source")
        if hasattr(os, "posix_fadvise"):
            os.posix_fadvise(stream.fileno(), offset, count, os.POSIX_FADV_DONTNEED)
    dtype = "<i2" if source.dtype == "I16" else "<u2"
    return np.frombuffer(raw, dtype=dtype).reshape(source.shape[1:])
