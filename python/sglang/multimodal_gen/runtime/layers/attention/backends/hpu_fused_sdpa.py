# SPDX-License-Identifier: Apache-2.0
"""Intel Gaudi attention: Habana's fused SDPA kernel (``FusedSDPA``)."""

import torch

from sglang.multimodal_gen.runtime.layers.attention.backends.attention_backend import (
    AttentionBackend,
    AttentionImpl,
    AttentionMetadata,
    trailing_padding_used_len,
)
from sglang.multimodal_gen.runtime.platforms import AttentionBackendEnum

# The kernel's exact softmax ("fast" trades ~1% relative error); recompute keeps the score matrix out of memory,
# so one call covers a whole MiniMax-H3 packed sequence (~38K rows at 768p).
_SOFTMAX_MODE = "None"
_RECOMPUTE = True


class HPUFusedSDPABackend(AttentionBackend):
    accept_output_buffer: bool = False

    @staticmethod
    def get_supported_head_sizes() -> list[int]:
        return [64, 128, 256]

    @staticmethod
    def get_enum() -> AttentionBackendEnum:
        return AttentionBackendEnum.HPU_FUSED_SDPA

    @staticmethod
    def get_impl_cls() -> type["HPUFusedSDPAImpl"]:
        return HPUFusedSDPAImpl


class HPUFusedSDPAImpl(AttentionImpl):
    def __init__(
        self,
        num_heads: int,
        head_size: int,
        causal: bool,
        softmax_scale: float,
        num_kv_heads: int | None = None,
        prefix: str = "",
        **extra_impl_args,
    ) -> None:
        from habana_frameworks.torch.hpex.kernels import FusedSDPA

        self._fused_sdpa = FusedSDPA
        self.causal = causal
        self.softmax_scale = softmax_scale

    def _attend(
        self, query: torch.Tensor, key: torch.Tensor, value: torch.Tensor
    ) -> torch.Tensor:
        """Attention over ``[B, H, S, D]`` tensors."""
        if self.causal and query.shape[-2] != key.shape[-2]:
            raise NotImplementedError(
                "causal attention with different query and key lengths"
            )
        if query.shape[1] != key.shape[1]:
            repeats = query.shape[1] // key.shape[1]
            key = key.repeat_interleave(repeats, dim=1)
            value = value.repeat_interleave(repeats, dim=1)
        return self._fused_sdpa.apply(
            query.contiguous(),
            key.contiguous(),
            value.contiguous(),
            None,
            0.0,
            self.causal,
            self.softmax_scale,
            _SOFTMAX_MODE,
            _RECOMPUTE,
        )

    def forward(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        attn_metadata: AttentionMetadata,
    ) -> torch.Tensor:
        output = self._attend(
            query.transpose(1, 2), key.transpose(1, 2), value.transpose(1, 2)
        )
        return output.transpose(1, 2)

    def _attend_packed(
        self, query: torch.Tensor, key: torch.Tensor, value: torch.Tensor
    ) -> torch.Tensor:
        """Attention over one packed ``[T, H, D]`` segment."""
        output = self._attend(
            query.transpose(0, 1).unsqueeze(0),
            key.transpose(0, 1).unsqueeze(0),
            value.transpose(0, 1).unsqueeze(0),
        )
        return output[0].transpose(0, 1)

    def forward_varlen(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        *,
        cu_seqlens: torch.Tensor,
        max_seqlen: int,
        cu_seqlens_host: tuple[int, ...] | None = None,
    ) -> torch.Tensor:
        bounds = (
            tuple(cu_seqlens_host)
            if cu_seqlens_host is not None
            else tuple(int(b) for b in cu_seqlens.tolist())
        )
        output = torch.zeros_like(query)
        used = trailing_padding_used_len(query.shape[0], max_seqlen, bounds)
        if used is not None:
            # One live sequence then padding: the padding rows stay zero.
            output[:used] = self._attend_packed(query[:used], key[:used], value[:used])
            return output
        for start, stop in zip(bounds[:-1], bounds[1:]):
            if stop > start:
                output[start:stop] = self._attend_packed(
                    query[start:stop], key[start:stop], value[start:stop]
                )
        return output
