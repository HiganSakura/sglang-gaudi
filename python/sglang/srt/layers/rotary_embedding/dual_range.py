"""M-RoPE whose YaRN extension leaves short requests on the native rope.

Static YaRN changes every position's rotation, so a short prompt served by a YaRN-extended checkpoint loses quality
against the native rope. ``DualRangeMRotaryEmbedding`` stacks both tables in one cos/sin cache: rows [0, N) are the
native rope (N = original_max_position_embeddings), rows [N, N + N * factor) the YaRN rope. The scheduler picks a
request's range once at admission (``managers/rope_window.py``) and ``ForwardBatch`` adds the request's offset (0 or
N) to all three M-RoPE components, so every kernel that indexes the cache by position needs no change.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional

import torch

from sglang.srt.layers.rotary_embedding.base import RotaryEmbedding
from sglang.srt.layers.rotary_embedding.mrope import YaRNScalingMRotaryEmbedding
from sglang.srt.layers.rotary_embedding.yarn import _extend_yarn_cache


def native_rope_window(
    rope_scaling: Optional[Dict[str, Any]], max_position: int
) -> Optional[int]:
    """N, the native positions, when YaRN M-RoPE extends them to more than N; else None."""
    if not rope_scaling or "mrope_section" not in rope_scaling:
        return None
    if rope_scaling.get("rope_type", rope_scaling.get("type")) != "yarn":
        return None
    if rope_scaling.get("video_rope", False):
        return None
    original = rope_scaling.get("original_max_position_embeddings")
    if original is None or int(original) >= max_position:
        return None
    return int(original)


class DualRangeMRotaryEmbedding(YaRNScalingMRotaryEmbedding):
    """YaRN M-RoPE with the native table stacked in front: position p of a native request reads row p, of a YaRN
    request row ``yarn_position_offset`` + p. ``max_position_embeddings`` is N, as for the YaRN class."""

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.yarn_position_offset = self.max_position_embeddings
        # Every row a recipe may index: the native window and the YaRN table as computed at init.
        self.table_rows = int(self.cos_sin_cache.shape[0])

    def _native_cos_sin_cache(self) -> torch.Tensor:
        """RotaryEmbedding._compute_cos_sin_cache over N positions (the YaRN class overrides _compute_inv_freq)."""
        inv_freq = RotaryEmbedding._compute_inv_freq(self, self.base)
        t = torch.arange(
            self.position_start,
            self.position_start + self.max_position_embeddings,
            dtype=torch.float,
        )
        freqs = torch.einsum("i,j -> ij", t, inv_freq)
        return torch.cat((freqs.cos(), freqs.sin()), dim=-1)

    def _compute_cos_sin_cache(self) -> torch.Tensor:
        native = self._native_cos_sin_cache()
        yarn = super()._compute_cos_sin_cache()
        return torch.cat((native, yarn.to(native.device)), dim=0)

    def _ensure_cos_sin_cache_length(self, needed_max_pos: int):
        """Grow the YaRN range to hold YaRN position ``needed_max_pos`` (a request position, before the offset)."""
        offset = self.yarn_position_offset
        yarn, _ = _extend_yarn_cache(
            cache=self.cos_sin_cache[offset:],
            compute_inv_freq=lambda: self._compute_inv_freq(self.scaling_factor),
            mscale=self.mscale,
            needed_max_pos=needed_max_pos,
        )
        if yarn.shape[0] + offset != self.cos_sin_cache.shape[0]:
            self.cos_sin_cache = torch.cat((self.cos_sin_cache[:offset], yarn), dim=0)


def offset_mrope_positions(
    positions: torch.Tensor,
    request_offsets: List[int],
    request_tokens: Optional[List[int]],
) -> torch.Tensor:
    """``positions`` [3, tokens] with request i's ``request_tokens[i]`` tokens moved by ``request_offsets[i]``, out of
    place. ``request_tokens`` may be None when every offset is the same."""
    first = request_offsets[0]
    if all(offset == first for offset in request_offsets):
        return positions if first == 0 else positions + first
    if request_tokens is None or sum(request_tokens) != positions.shape[-1]:
        raise RuntimeError(
            f"rope offsets for {len(request_offsets)} requests over {positions.shape[-1]} tokens need each "
            f"request's token count; got {request_tokens}"
        )
    per_token = torch.repeat_interleave(
        torch.tensor(request_offsets, dtype=positions.dtype),
        torch.tensor(request_tokens, dtype=torch.int64),
    )
    return positions + per_token.to(positions.device, non_blocking=True)
