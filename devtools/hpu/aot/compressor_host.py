"""The `Compressor`, on the host.

`compress_ratio` consecutive tokens are pooled into one KV latent by a softmax over
a learned gate. From `inference/model.py`:

    if ratio == 1:                       # nothing to pool
        return self.norm(self.wkv(x))
    x = x.float()
    kv, score = self.wkv(x), self.wgate(x)
    if start_pos == 0:
        should_compress = seqlen >= ratio
        remainder = seqlen % ratio
        cutoff = seqlen - remainder
        if remainder:                    # trailing partial group waits in the state
            kv, self.kv_state[:bsz, :remainder] = kv.split([cutoff, remainder], dim=1)
            score, self.score_state[:bsz, :remainder] = score.split([cutoff, remainder], dim=1)
        kv = kv.unflatten(1, (-1, ratio))
        score = score.unflatten(1, (-1, ratio))
        kv = (kv * score.softmax(dim=2)).sum(dim=2)
    else:                                # one token per step
        should_compress = (start_pos + 1) % ratio == 0
        slot = start_pos % ratio
        self.kv_state[:bsz, slot] = kv.squeeze(1)
        self.score_state[:bsz, slot] = score.squeeze(1)
        if should_compress:
            kv = (self.kv_state[:bsz] * self.score_state[:bsz].softmax(dim=1)).sum(dim=1, keepdim=True)
    if not should_compress:
        return None
    return self.norm(kv.to(dtype))

**Only four layers have one** -- `kv_source_layers = [2, 8, 14, 20]` -- and the
checkpoint agrees: it carries `layers.{2,8,14,20}.attn.compressor.*`, with `wgate`
present for 2, 8 and 14 only, because layer 20 has `compress_ratio == 1` and a plain
projection has nothing to gate.

**This runs on the host rather than in a recipe.** The whole computation is two
matmuls against a 5120-wide activation, a softmax over at most `ratio` elements per
group, and an RMSNorm -- on a 512-wide output, over at most nine groups for the
prompts this driver is used with. A recipe would add a compile step and a
declaration for arithmetic that is smaller than the engram's hash, which is
already a host path for the same reason.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch

#: The latent width. `Compressor.wkv` and `wgate` are `(head_dim, dim)`.
HEAD_DIM = 512
DIM = 5120


def rms_norm(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    """**`weight`, not `1 + weight`.** The reference's `RMSNorm.forward` multiplies
    by the weight directly, unlike some implementations that learn an offset.
    """
    return x * torch.rsqrt(x.float().pow(2).mean(-1, keepdim=True) + eps) * weight.float()


class Compressor:
    """One layer's compressor, with the decode state it carries across steps."""

    def __init__(self, checkpoint: Path, weight_map: dict, layer: int, ratio: int):
        self.layer = layer
        self.ratio = ratio
        prefix = f"layers.{layer}.attn.compressor"
        self.norm_key = f"{prefix}.norm.weight"
        self.wkv_key = f"{prefix}.wkv.weight"
        self.wgate_key = f"{prefix}.wgate.weight"
        self.checkpoint = checkpoint
        self.weight_map = weight_map
        self._handles: dict = {}
        # (batch, ratio, head_dim), carried across decode steps
        self.kv_state = torch.zeros(1, ratio, HEAD_DIM, dtype=torch.float32)
        self.score_state = torch.full((1, ratio, HEAD_DIM), float("-inf"),
                                      dtype=torch.float32)

    def _tensor(self, key: str) -> torch.Tensor:
        from safetensors import safe_open

        if key not in self._handles:
            self._handles[key] = safe_open(
                str(self.checkpoint / self.weight_map[key]), framework="pt")
        return self._handles[key].get_tensor(key)

    def reset(self) -> None:
        self.kv_state.zero_()
        self.score_state.fill_(float("-inf"))

    def forward(self, x: torch.Tensor, start_pos: int):
        """`x` is `[1, seqlen, 5120]` bf16; returns `[1, groups, 512]` bf16 or None.

        None means the current group is still filling up, which is what the
        reference returns and what makes the caller skip the concatenation.
        """
        bsz, seqlen, _ = x.shape
        ratio = self.ratio
        dtype = x.dtype
        norm_w = self._tensor(self.norm_key)
        if ratio == 1:
            kv = x.float() @ self._tensor(self.wkv_key).float().T
            return rms_norm(kv, norm_w, EPS).to(dtype)

        xf = x.float()
        kv = xf @ self._tensor(self.wkv_key).float().T    # [1, s, 512]
        score = xf @ self._tensor(self.wgate_key).float().T

        if start_pos == 0:
            should_compress = seqlen >= ratio
            remainder = seqlen % ratio
            cutoff = seqlen - remainder
            if remainder:
                kv, self.kv_state[:bsz, :remainder] = kv.split([cutoff, remainder], dim=1)
                score, self.score_state[:bsz, :remainder] = score.split(
                    [cutoff, remainder], dim=1)
            if not should_compress:
                return None
            kv = kv.unflatten(1, (-1, ratio))
            score = score.unflatten(1, (-1, ratio))
            pooled = (kv * score.softmax(dim=2)).sum(dim=2)
        else:
            should_compress = (start_pos + 1) % ratio == 0
            slot = start_pos % ratio
            self.kv_state[:bsz, slot] = kv.squeeze(1)
            self.score_state[:bsz, slot] = score.squeeze(1)
            if not should_compress:
                return None
            pooled = (self.kv_state[:bsz]
                      * self.score_state[:bsz].softmax(dim=1)).sum(dim=1, keepdim=True)

        return rms_norm(pooled, norm_w, EPS).to(dtype)


#: `args.norm_eps`, which is `1e-20` for this model.
EPS = 1e-20


def load_compressors(checkpoint: Path, layers: int, ratios: list[int]) -> dict:
    """One `Compressor` per source layer. Only those layers have weights."""
    weight_map = json.loads(
        (checkpoint / "model.safetensors.index.json").read_text())["weight_map"]
    out = {}
    for layer in range(layers):
        if f"layers.{layer}.attn.compressor.wkv.weight" not in weight_map:
            continue
        out[layer] = Compressor(checkpoint, weight_map, layer, ratios[layer])
    return out


# --------------------------------------------------------------------------
# RoPE, then fp4 with E4M3 scales -- the two things `_compress_kv` does to the
# latent before writing it to the cache
# --------------------------------------------------------------------------

#: The codebook, and the group size the compressed cache uses.
E2M1 = torch.tensor(
    [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
     -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0], dtype=torch.float32)
FP4_MAX = 6.0
GROUP = 16
ROPE_HEAD_DIM = 64


def apply_rope_inverse_complex(x: torch.Tensor, cos: torch.Tensor,
                               sin: torch.Tensor) -> torch.Tensor:
    """Rotate the last `ROPE_HEAD_DIM` dims, adjacent elements as complex pairs.

    `apply_rotary_emb` does `view_as_complex(unflatten(-1, (-1, 2)))` and
    multiplies by `freqs_cis`, so elements `(2k, 2k+1)` rotate together as one
    complex number. Rotating with a *cos/sin* table rather than a complex one is
    the same arithmetic without the dtype dance.
    """
    rd = cos.shape[-1] * 2
    head, tail = x[..., :-rd], x[..., -rd:]
    pairs = tail.float().unflatten(-1, (-1, 2))
    real, imag = pairs[..., 0], pairs[..., 1]
    rotated = torch.stack((real * cos - imag * sin, real * sin + imag * cos), dim=-1)
    return torch.cat((head, rotated.flatten(-2)), dim=-1)


#: `inference/config.json`'s rotary constants. A layer that compresses uses the
#: longer context and the larger theta; one that does not uses the base value and
#: no YaRN. `Attention.__init__` picks between them on `compress_ratio`.
ROPE_THETA = 10000.0
COMPRESS_ROPE_THETA = 160000.0
ROPE_ORIGINAL_MAX_POSITION = 65536
ROPE_YARN_FACTOR = 16.0
ROPE_BETA_FAST = 32.0
ROPE_BETA_SLOW = 1.0


def rope_table_for(rows_positions: torch.Tensor, layer: int,
                   compress_ratio: int) -> tuple:
    """`cos`/`sin` of the rotary angles at the given positions.

    **The reference's form, not the kernel's.** `precompute_freqs_cis` returns
    complex exponentials and `apply_rotary_emb` takes *adjacent* element pairs as
    complex numbers (`unflatten(-1, (-1, 2))` then `view_as_complex`). The
    driver's `rope_table_bytes` builds a **blocked** table -- all cosines then all
    sines -- because that is what the Gaudi rope kernel wants. The two are not
    interchangeable, and this function has to match the reference's.

    So: `dim/2` frequencies, `cos` and `sin` shaped `[positions, dim/2]`, applied
    to adjacent pairs. A compressed latent for group `j` takes position
    `j * ratio`, which is why this takes positions rather than a row count.
    """
    import math

    dim = ROPE_HEAD_DIM
    half = dim // 2
    if compress_ratio:
        base, original = COMPRESS_ROPE_THETA, ROPE_ORIGINAL_MAX_POSITION
    else:
        base, original = ROPE_THETA, 0

    i = torch.arange(0, dim, 2, dtype=torch.float32)
    freqs = 1.0 / (base ** (i / dim))
    if original > 0:
        def corrected_dim(rotations: float) -> float:
            return (dim * math.log(original / (rotations * 2 * math.pi))
                    / (2 * math.log(base)))

        low = max(math.floor(corrected_dim(ROPE_BETA_FAST)), 0)
        high = min(math.ceil(corrected_dim(ROPE_BETA_SLOW)), dim - 1)
        ramp = ((torch.arange(half, dtype=torch.float32) - low)
                / max(high - low, 1e-3)).clamp(0, 1)
        smooth = 1 - ramp
        freqs = freqs / ROPE_YARN_FACTOR * (1 - smooth) + freqs * smooth

    angles = torch.outer(rows_positions.float(), freqs)          # [positions, dim/2]
    return angles.cos(), angles.sin()


def quantize_fp4_e4m3(x: torch.Tensor, group: int = GROUP) -> torch.Tensor:
    """`fp4_act_quant(x, 16, True, scale_dtype=float8_e4m3fn)`, as a round trip.

    In place means quantise and dequantise, so the caller sees the precision loss
    and not the packing. The scales are E4M3 rather than E8M0 -- that is the
    compressed-KV variant, and it is why an all-zero group still keeps a nonzero
    scale (`amax.clamp_min(6 * 2**-9)`).
    """
    width = x.shape[-1]
    blocks = x.float().reshape(*x.shape[:-1], width // group, group)
    amax = blocks.abs().amax(dim=-1, keepdim=True).clamp_min(FP4_MAX * 2 ** -9)
    scales = (amax / FP4_MAX).to(torch.float8_e4m3fn).float()
    q = (blocks / scales).clamp(-FP4_MAX, FP4_MAX)
    return (q * scales).reshape(x.shape)


def pack_rows(values: torch.Tensor, group: int = GROUP) -> bytes:
    """A row as the cache stores it: `width/2` code bytes then `width/group` scales.

    Matches `unpack_fp4`'s inverse exactly -- two codes per byte, **low nibble
    first**, then one E4M3 scale byte per group.
    """
    width = values.shape[-1]
    lead = values.shape[:-1]
    blocks = values.float().reshape(*lead, width // group, group)
    amax = blocks.abs().amax(dim=-1, keepdim=True).clamp_min(FP4_MAX * 2 ** -9)
    # Keep the fp8 tensor's own shape and view *that*; viewing a squeezed byte
    # tensor is how the trailing group axis went missing.
    scales = (amax / FP4_MAX).to(torch.float8_e4m3fn)
    q = (blocks / scales.float()).clamp(-FP4_MAX, FP4_MAX)
    codes = (q.unsqueeze(-1) - E2M1).abs().argmin(dim=-1).to(torch.uint8)
    pairs = codes.reshape(*lead, width // 2, 2)
    packed = (pairs[..., 0] | (pairs[..., 1] << 4)).to(torch.uint8)
    return torch.cat((packed.reshape(*lead, width // 2),
                      scales.view(torch.uint8).reshape(*lead, width // group)),
                     dim=-1).numpy().tobytes()


# --------------------------------------------------------------------------
# the index key: `Indexer.wk` then `k_norm`, rotated, quantised with E8M0
# --------------------------------------------------------------------------

INDEX_HEAD_DIM = 128
INDEX_GROUP = 32


def round_scale_e8m0(amax: torch.Tensor, inv: float) -> torch.Tensor:
    """`fast_round_scale`: the next power of two at or above `amax * inv`."""
    v = amax * inv
    mantissa, exponent = torch.frexp(v)
    ceil_log2 = torch.where(mantissa == 0.5, exponent - 1, exponent)
    return torch.ldexp(torch.ones_like(v), ceil_log2)


def quantize_fp4_e8m0(x: torch.Tensor, group: int = INDEX_GROUP) -> torch.Tensor:
    """`fp4_act_quant(x, 32, True)` -- the indexer's variant, E8M0 scales.

    The difference from the compressed-KV variant is the scale format and the
    `clamp_min`: the indexer uses `6 * 2**-126` (the smallest normal fp32-ish
    bound) where the KV path uses `6 * 2**-9`.
    """
    width = x.shape[-1]
    blocks = x.float().reshape(*x.shape[:-1], width // group, group)
    amax = blocks.abs().amax(dim=-1, keepdim=True).clamp_min(FP4_MAX * 2 ** -126)
    scales = round_scale_e8m0(amax, 1.0 / FP4_MAX)
    q = (blocks / scales).clamp(-FP4_MAX, FP4_MAX)
    return (q * scales).reshape(x.shape)


class IndexKeys:
    """`Indexer.wk` + `k_norm` for the layers that own index keys.

    `owns_k` is `layer_id in kv_source_layers` -- the same four layers as the
    compressor, because the index keys are derived from the compressor's latent
    and a layer that does not compress has nothing to derive them from.
    """

    def __init__(self, checkpoint: Path, weight_map: dict, layer: int):
        self.layer = layer
        prefix = f"layers.{layer}.attn.indexer"
        self.wk_key = f"{prefix}.wk.weight"
        self.norm_key = f"{prefix}.k_norm.weight"
        self.checkpoint = checkpoint
        self.weight_map = weight_map
        self._handles: dict = {}

    def _tensor(self, key: str) -> torch.Tensor:
        from safetensors import safe_open

        if key not in self._handles:
            self._handles[key] = safe_open(
                str(self.checkpoint / self.weight_map[key]), framework="pt")
        return self._handles[key].get_tensor(key)

    def forward(self, latent: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        k = latent.float() @ self._tensor(self.wk_key).float().T
        k = rms_norm(k, self._tensor(self.norm_key), EPS)
        k = apply_rope_inverse_complex(k, cos, sin)
        return quantize_fp4_e8m0(k)
