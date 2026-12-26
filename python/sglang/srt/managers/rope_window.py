"""Per-request rope range for a YaRN-extended M-RoPE model (layers/rotary_embedding/dual_range.py).

A request whose prompt and output fit the native window runs on the native rope; a longer one on YaRN. The choice is
made once at admission and holds for the request's life. The two ranges give different KV for the same tokens, so
native requests carry their own radix-cache namespace (``extra_key``), which also seeds the hierarchical cache's
storage keys (mem_cache/utils.py storage_namespace_seed). YaRN requests keep the namespace they arrived with: the
records a YaRN-only server stored stay valid for them.
"""

from __future__ import annotations

import logging
from typing import Optional

import msgspec

from sglang.srt.layers.rotary_embedding.dual_range import native_rope_window
from sglang.srt.utils.hf_transformers.common import get_rope_config

logger = logging.getLogger(__name__)

NATIVE_ROPE_NAMESPACE = "rope=native"

# An unbounded request (no max_new_tokens) runs native only with this much output room inside the window, and is
# capped there. The Qwen3 model cards' recommended output length for most queries.
UNBOUNDED_NATIVE_OUTPUT_ROOM = 32768


class RopeChoice(msgspec.Struct, frozen=True):
    position_offset: int
    max_new_tokens: int

    @property
    def is_native(self) -> bool:
        return self.position_offset == 0


class RopeWindow(msgspec.Struct, frozen=True):
    native_positions: int

    @classmethod
    def from_text_config(
        cls, *, text_config, model_is_mrope: bool
    ) -> Optional["RopeWindow"]:
        _, rope_scaling = get_rope_config(text_config)
        native = native_rope_window(rope_scaling, text_config.max_position_embeddings)
        if native is None:
            return None
        if not model_is_mrope:
            # The offset is applied to M-RoPE positions only; 1-D positions would read native rows for every request.
            raise ValueError(
                "a YaRN M-RoPE model served without M-RoPE positions (language-model-only) cannot pick a rope "
                "range per request"
            )
        return cls(native_positions=native)

    def choose(
        self,
        *,
        prompt_len: int,
        requested_max_new_tokens: Optional[int],
        max_new_tokens: int,
    ) -> RopeChoice:
        """``max_new_tokens`` is the request's bound after the scheduler's clamps."""
        window = self.native_positions
        if requested_max_new_tokens is None:
            fits = prompt_len + UNBOUNDED_NATIVE_OUTPUT_ROOM <= window
            bound = min(max_new_tokens, window - prompt_len) if fits else max_new_tokens
        else:
            fits = prompt_len + max_new_tokens <= window
            bound = max_new_tokens
        return RopeChoice(position_offset=0 if fits else window, max_new_tokens=bound)

    def assign(self, req, requested_max_new_tokens: Optional[int]) -> None:
        """Fix ``req``'s rope range: its position offset, output bound and cache namespace."""
        prompt_len = len(req.origin_input_ids)
        choice = self.choose(
            prompt_len=prompt_len,
            requested_max_new_tokens=requested_max_new_tokens,
            max_new_tokens=req.sampling_params.max_new_tokens,
        )
        req.rope_position_offset = choice.position_offset
        req.sampling_params.max_new_tokens = choice.max_new_tokens
        if req.sampling_params.min_new_tokens > choice.max_new_tokens:
            req.sampling_params.min_new_tokens = choice.max_new_tokens
        if choice.is_native:
            req.extra_key = (
                f"{req.extra_key}|{NATIVE_ROPE_NAMESPACE}"
                if req.extra_key
                else NATIVE_ROPE_NAMESPACE
            )
            return
        logger.info(
            "rope: request %s runs YaRN (prompt %d + up to %d new tokens > native window %d); prefixes cached by "
            "native-rope requests are not reused",
            req.rid,
            prompt_len,
            choice.max_new_tokens,
            self.native_positions,
        )
