"""The engram, on the host, for one layer of one step.

Two pieces are transcribed from `python/sglang/srt/layers/engram.py` rather than
imported -- `engram_gate` and the lookup's dequantisation -- because importing that
module pulls in the sglang stack and this driver has to reach its own bridge check
with `habana_frameworks` absent. The arithmetic is the fork's, and
`ARCHIVE.md` says why it is a *host* path and not a shortcut: the hash
carries ~2**46 and Gaudi cannot gather with an int64 index.

The table is read by row from the checkpoint instead of materialised. It is
3.84e8 x 256 bytes per layer -- 98 GB, 196 GB for both -- and a step looks up 24
rows. `Engram.forward` in the fork takes exactly this: an ``emb`` computed outside
the layer loop.

**The activation quantisation before ``wkv`` is not reproduced.** The reference
quantises the activation to fp8 before the gemm (`act_quant` in `linear()`); this
dequantises the weight and multiplies in bf16. That is a small numerical difference
and it is deliberate, not overlooked.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch

FP8_BLOCK_SIZE = 32

#: The engram's own constants, from `config.json`'s `text_config`.
HEAD_DIM = 256
HC_MULT = 4
DIM = 5120
N_HASH_COLS = 24
EPS = 1e-20
CLAMP_VALUE = 1e-6


def _fp8_scale_codes(scale: torch.Tensor) -> np.ndarray:
    """E8M0 raw bytes, which is how the scale is stored."""
    return scale.view(torch.uint8).numpy()


def _e4m3_decode(codes: np.ndarray) -> np.ndarray:
    bits = codes.astype(np.int32)
    exponent, mantissa = (bits >> 3) & 15, bits & 7
    normal = (1.0 + mantissa / 8.0) * np.exp2(exponent - 7.0)
    value = np.where(exponent == 0, mantissa * 2.0 ** -9, normal)
    value = np.where((bits & 127) == 127, np.nan, value)
    return np.where((bits & 128) != 0, -value, value)


def _ue8m0_decode(codes: np.ndarray) -> np.ndarray:
    value = np.exp2(codes.astype(np.float32) - 127.0)
    return np.where(codes == 255, np.nan, value)


class EngramLayer:
    """One engram layer's weights, read from the checkpoint on demand."""

    def __init__(self, checkpoint: Path, weight_map: dict, layer_id: int):
        self.layer_id = layer_id
        prefix = f"layers.{layer_id}.engram"
        self.embed_key = f"{prefix}.embed.weight"
        self.embed_scale_key = f"{prefix}.embed.scale"
        self.wkv_key = f"{prefix}.wkv.weight"
        self.wkv_scale_key = f"{prefix}.wkv.scale"
        self.q_key = f"{prefix}.q_weight"
        self.k_key = f"{prefix}.k_weight"
        self.checkpoint = checkpoint
        self.weight_map = weight_map
        self._handles: dict = {}

    def _handle(self, key: str):
        from safetensors import safe_open

        if key not in self._handles:
            self._handles[key] = safe_open(
                str(self.checkpoint / self.weight_map[key]), framework="pt"
            )
        return self._handles[key]

    def lookup(self, hash_ids: np.ndarray) -> torch.Tensor:
        """`emb` for this step: the rows `hash_ids` names, dequantised.

        One fp8 row of `dim` values plus `dim // 32` e8m0 scale bytes -- the same
        layout as `ParallelEngramEmbedding`, a scale per 32 values along `dim`.
        """
        rows = hash_ids.reshape(-1).tolist()
        weight = self._handle(self.embed_key).get_slice(self.embed_key)[rows]
        scale = self._handle(self.embed_scale_key).get_slice(self.embed_scale_key)[rows]
        values = _e4m3_decode(weight.view(torch.uint8).numpy())
        scales = _ue8m0_decode(_fp8_scale_codes(scale))
        dequant = values.reshape(len(rows), HEAD_DIM // FP8_BLOCK_SIZE, FP8_BLOCK_SIZE)
        dequant = dequant * scales.reshape(len(rows), HEAD_DIM // FP8_BLOCK_SIZE, 1)
        out = dequant.reshape(1, len(rows), HEAD_DIM).astype(np.float32)
        return torch.from_numpy(out).to(torch.bfloat16)

    def wkv(self, emb: torch.Tensor) -> torch.Tensor:
        """`wkv(emb.flatten(-2))` -- [1, 6144] -> [1, 25600].

        The weight is (25600, 6144) fp8 with a per-32x32 block scale, which is
        `Linear`'s layout, not the embedding's per-row one.
        """
        flat = emb.flatten(-2).float().numpy()                    # [1, 6144]
        weight_handle = self._handle(self.wkv_key)
        scale_handle = self._handle(self.wkv_scale_key)
        rows, cols = 25600, 6144
        blocks_r, blocks_c = rows // FP8_BLOCK_SIZE, cols // FP8_BLOCK_SIZE
        scale = scale_handle.get_slice(self.wkv_scale_key)[:].view(torch.uint8).numpy()
        scale = _ue8m0_decode(scale.reshape(blocks_r, blocks_c))
        out = np.zeros((flat.shape[0], rows), dtype=np.float64)
        # Block rows in chunks: the full dequantised weight is 655 MB in f32 and
        # there is no reason to hold it.
        for start in range(0, rows, 2048):
            stop = min(start + 2048, rows)
            chunk = weight_handle.get_slice(self.wkv_key)[start:stop]
            values = _e4m3_decode(chunk.view(torch.uint8).numpy())
            values = values.reshape(stop - start, blocks_c, FP8_BLOCK_SIZE)
            # **One scale per 32x32 block**, so a scale row covers 32 *weight*
            # rows: it has to be repeated, not broadcast. `Linear` builds the
            # scale as ((out + 31) // 32, (in + 31) // 32) for exactly this.
            n = stop - start
            block_rows = scale[start // FP8_BLOCK_SIZE:
                               (stop + FP8_BLOCK_SIZE - 1) // FP8_BLOCK_SIZE]
            expanded = np.repeat(block_rows, FP8_BLOCK_SIZE, axis=0)[:n]
            values = values * expanded[:, :, None]
            values = values.reshape(stop - start, cols)
            out[:, start:stop] = flat @ values.T
        return torch.from_numpy(out).to(torch.bfloat16)

    def qk(self):
        """`q_weight` and `k_weight`, which `engram_gate` takes separately."""
        return (self._handle(self.q_key).get_tensor(self.q_key),
                self._handle(self.k_key).get_tensor(self.k_key))


def engram_gate(x, kv, q_weight, k_weight, eps=EPS, clamp_value=CLAMP_VALUE):
    """`layers/engram.py::engram_gate`, transcribed.

    x [T, hc_mult, dim]; kv [T, (hc_mult + 1) * dim] holds one key per hc copy
    followed by the shared value. Adds the gated value to every copy.
    """
    hc_mult, dim = x.shape[-2:]
    key, value = kv.split([hc_mult * dim, dim], dim=-1)
    key = key.float().unflatten(-1, (hc_mult, dim))
    weight = q_weight.float() * k_weight.float()
    h = x.float()
    rstd = torch.rsqrt(h.square().mean(-1) + eps) * torch.rsqrt(
        key.square().mean(-1) + eps)
    dot = (h * weight * key).sum(-1) * rstd * dim ** -0.5
    gate = torch.sigmoid(torch.copysign(dot.abs().clamp_min(clamp_value).sqrt(), dot))
    return (h + gate.unsqueeze(-1) * value.float().unsqueeze(-2)).to(x.dtype)
