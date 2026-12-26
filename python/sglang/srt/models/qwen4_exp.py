"""Inference-only Qwen4-Exp (text + VL) on the Qwen3.5 backbone."""

import math
import os
from contextlib import nullcontext
from typing import Any, Iterable, Optional, Set, Tuple, Union

import msgspec
import numpy as np
import torch
import torch.nn.functional as F
import triton
import triton.language as tl
from torch import nn

from sglang.kernels.ops.elementwise.elementwise import fused_sigmoid_mul
from sglang.srt.configs.qwen4_exp import Qwen4ExpConfig, Qwen4ExpTextConfig
from sglang.srt.distributed import tensor_model_parallel_all_reduce
from sglang.srt.distributed.device_communicators.pynccl_allocator import (
    use_symmetric_memory,
)
from sglang.srt.environ import envs
from sglang.srt.eplb.expert_distribution import get_global_expert_distribution_recorder
from sglang.srt.eplb.expert_location import ModelConfigForExpertLocation
from sglang.srt.layers.communicator import get_attn_tp_context
from sglang.srt.layers.dp_attention import (
    attn_tp_all_gather,
    attn_tp_all_reduce,
    dp_gather_replicate,
    dp_scatter,
    get_dp_global_num_tokens,
    get_global_dp_buffer,
    get_local_dp_buffer,
    is_allocation_symmetric,
    is_dp_attention_enabled,
)
from sglang.srt.layers.hyperconnection import (
    GatedResidual,
    HyperConnectionConfig,
)
from sglang.srt.layers.linear import ReplicatedLinear
from sglang.srt.layers.logits_processor import LogitsProcessorOutput
from sglang.srt.layers.moe import get_moe_a2a_backend, should_use_dp_reduce_scatterv
from sglang.srt.layers.moe.fused_moe_triton.layer import FusedMoE
from sglang.srt.layers.quantization.base_config import QuantizationConfig
from sglang.srt.layers.quantization.modelopt_quant import (
    ModelOptMixedPrecisionConfig,
)
from sglang.srt.layers.quantization.unquant import UnquantizedEmbeddingMethod
from sglang.srt.layers.radix_attention import RadixAttention
from sglang.srt.layers.radix_linear_attention import RadixLinearAttention
from sglang.srt.layers.utils import PPMissingLayer, get_layer_id
from sglang.srt.layers.vocab_parallel_embedding import VocabParallelEmbedding
from sglang.srt.model_executor.forward_batch_info import (
    ForwardBatch,
    ForwardMode,
    PPProxyTensors,
)
from sglang.srt.model_executor.forward_context import (
    get_attn_backend,
    get_req_to_token_pool,
)
from sglang.srt.model_executor.runner import get_is_capture_mode
from sglang.srt.model_loader.weight_utils import default_weight_loader
from sglang.srt.models.qwen3_5 import (
    Qwen3_5AttentionDecoderLayer,
    Qwen3_5ForCausalLM,
    Qwen3_5GatedDeltaNet,
    Qwen3_5LinearDecoderLayer,
)
from sglang.srt.models.qwen3_vl import Qwen3VLForConditionalGeneration
from sglang.srt.models.qwen4_exp_ple_table import (
    allocate_ple_host_table,
    gather_ple_rows_on_host,
    make_ple_file_prefetcher,
    make_ple_file_rss_trimmer,
    ple_head_vocab_sizes,
    ple_layer_multipliers,
)
from sglang.srt.runtime_context import get_parallel, get_spec
from sglang.srt.utils import get_bool_env_var, is_hip, is_hpu, logger

_use_aiter = get_bool_env_var("SGLANG_USE_AITER") and is_hip()
_is_hpu = is_hpu()

# Decode/verify-sized batches only: at prefill sizes both chains are compute
# bound and serializing them on one stream is faster than contending.
_QSA_INDEXER_OVERLAP_TOKEN_THRESHOLD = 1024


def _ple_table_is_fp8(
    config: Qwen4ExpTextConfig,
    quant_config: Optional[QuantizationConfig],
    prefix: str,
) -> bool:
    """fp8 PLE shards: declared by config, an fp8 checkpoint, or a ModelOpt
    MIXED_PRECISION entry for the ngram table (nvidia/*-Flash-Next-NVFP4)."""
    if config.ple_embedding_dtype == "float8_e4m3fn":
        return True
    if quant_config is None:
        return False
    if quant_config.get_name() == "fp8":
        return True
    if isinstance(quant_config, ModelOptMixedPrecisionConfig):
        return quant_config.resolve_quant_algo(prefix) == "FP8"
    return False


def _get_ple_forward_mode(forward_batch: ForwardBatch) -> ForwardMode:
    if forward_batch._original_forward_mode is not None:
        return forward_batch._original_forward_mode
    return forward_batch.forward_mode


def _get_processed_token_count(
    forward_batch: ForwardBatch, physical_tokens: int
) -> int:
    processed_tokens = forward_batch.global_num_token_non_padded_cpu
    if processed_tokens is None and forward_batch.extend_seq_lens_cpu is not None:
        processed_tokens = sum(forward_batch.extend_seq_lens_cpu)
    if processed_tokens is None:
        return physical_tokens
    processed_tokens = int(processed_tokens)
    if not 0 <= processed_tokens <= physical_tokens:
        raise RuntimeError(
            f"invalid PLE token counts: {processed_tokens=}, {physical_tokens=}"
        )
    return processed_tokens


class _PLEBatch(msgspec.Struct, frozen=True):
    mode: ForwardMode
    use_decode_fast_path: bool
    physical_tokens: int
    processed_tokens: int
    lengths: torch.Tensor
    row_width: int
    req_indices: torch.Tensor
    token_offsets: torch.Tensor
    valid_tokens: torch.Tensor
    state_indices: torch.Tensor
    # The N-gram history and its token layout are on the history pool's device:
    # the host on Gaudi (NGramPool), the tokens' device elsewhere.
    ngram_context: Optional[torch.Tensor]
    ngram_req_indices: Optional[torch.Tensor]
    ngram_token_offsets: Optional[torch.Tensor]
    ngram_eos_token_id: Optional[int]


def _prepare_ple_batch(
    input_ids: torch.Tensor,
    forward_batch: ForwardBatch,
    *,
    ngram_size: Optional[int],
    ngram_eos_token_id: Optional[int],
) -> Optional[_PLEBatch]:
    """Prepare the token layout and the shared N-gram history once per forward."""

    if forward_batch.tbo_parent_token_range is not None:
        raise NotImplementedError("Qwen4 PLE is not compatible with two-batch overlap")
    spec_algorithm = forward_batch.spec_algorithm
    if spec_algorithm is not None and spec_algorithm.is_ngram():
        raise NotImplementedError("Qwen4 PLE does not support NGRAM speculation")
    if (
        forward_batch.spec_info is not None
        and getattr(forward_batch.spec_info, "topk", 1) != 1
    ):
        raise NotImplementedError("Qwen4 PLE speculative decoding supports only topk=1")

    mode = _get_ple_forward_mode(forward_batch)
    get_req_to_token_pool().ple_window_cache = None
    if mode.is_idle():
        return None
    if mode.is_decode() and input_ids.device.type == "hpu":
        return _prepare_ple_decode_batch_on_host(
            input_ids,
            forward_batch,
            ngram_size=ngram_size,
            ngram_eos_token_id=ngram_eos_token_id,
        )
    if mode.is_target_verify() and input_ids.device.type == "hpu":
        return _prepare_ple_verify_batch_on_host(
            input_ids,
            forward_batch,
            ngram_size=ngram_size,
            ngram_eos_token_id=ngram_eos_token_id,
        )
    use_decode_fast_path = (
        envs.SGLANG_ENABLE_QWEN4_PLE_FUSION.get() and mode.is_decode()
    )

    if input_ids.dim() > 1:
        input_ids = input_ids.reshape(-1)
    physical_tokens = input_ids.shape[0]
    processed_tokens = _get_processed_token_count(forward_batch, physical_tokens)
    tokens = input_ids[:processed_tokens]
    positions = torch.arange(processed_tokens, device=tokens.device, dtype=torch.long)

    if mode.is_target_verify():
        assert forward_batch.spec_info is not None
        row_width = int(forward_batch.spec_info.draft_token_num)
        if row_width <= 0 or processed_tokens % row_width != 0:
            raise RuntimeError(
                "target verify rows must contain complete draft strides: "
                f"{processed_tokens=} {row_width=}"
            )
        sequence_count = processed_tokens // row_width
        # Eager verify rows can be shorter than the row stride;
        # ignore the synthetic one-token lengths from DP attention's verify-as-EXTEND.
        lengths = (
            forward_batch.extend_seq_lens[:sequence_count].long()
            if forward_batch.forward_mode.is_target_verify()
            and forward_batch.extend_seq_lens is not None
            else torch.full(
                (sequence_count,),
                row_width,
                dtype=torch.long,
                device=tokens.device,
            )
        )
        if lengths.shape[0] != sequence_count:
            raise RuntimeError(
                "target verify length metadata does not match its fixed rows: "
                f"{lengths.shape[0]=} {sequence_count=}"
            )
        req_indices = torch.div(positions, row_width, rounding_mode="floor")
        token_offsets = positions - req_indices * row_width
    elif mode.is_decode():
        lengths = torch.ones(processed_tokens, dtype=torch.long, device=tokens.device)
        row_width = 1
        req_indices = positions
        token_offsets = torch.zeros_like(positions)
    else:
        if forward_batch.extend_seq_lens is None:
            raise RuntimeError(f"PLE requires sequence lengths in {mode!r}")
        lengths = forward_batch.extend_seq_lens.long()
        extend_seq_lens_cpu = forward_batch.extend_seq_lens_cpu
        row_width = (
            max(extend_seq_lens_cpu, default=0)
            if extend_seq_lens_cpu is not None
            else processed_tokens
        )
        query_start_loc = torch.cat(
            [lengths.new_zeros(1), torch.cumsum(lengths, dim=0)]
        )
        sequence_count = lengths.shape[0]
        req_indices = torch.searchsorted(query_start_loc, positions, right=True) - 1
        if processed_tokens:
            req_indices = req_indices.clamp(min=0, max=sequence_count - 1)
        token_offsets = positions - query_start_loc.index_select(0, req_indices)

    sequence_count = lengths.shape[0]
    if use_decode_fast_path:
        # One token per decode row: every offset is valid, no index-select needed.
        valid_tokens = torch.ones(
            processed_tokens, dtype=torch.bool, device=tokens.device
        )
    else:
        valid_tokens = token_offsets < lengths.index_select(0, req_indices)

    state_indices = (
        get_req_to_token_pool()
        .get_mamba_indices(forward_batch.req_pool_indices[:sequence_count])
        .long()
    )

    # CUDA graph padding uses request slot 0, which may belong to a real request.
    # Map padded sequences to the state pools' reserved dummy slot instead.
    out_cache_loc = forward_batch.out_cache_loc
    if use_decode_fast_path:
        if out_cache_loc is not None:
            state_indices = torch.where(
                out_cache_loc[:sequence_count].ne(0),
                state_indices,
                torch.zeros_like(state_indices),
            )
    else:
        valid = lengths.ne(0)
        if out_cache_loc is not None and mode.is_decode():
            valid = valid & out_cache_loc[:sequence_count].ne(0)
        elif out_cache_loc is not None and mode.is_target_verify():
            valid = valid & out_cache_loc[:processed_tokens].reshape(
                sequence_count, row_width
            ).ne(0).any(dim=1)
        state_indices = torch.where(
            valid, state_indices, torch.zeros_like(state_indices)
        )

    ngram_context = None
    ngram_req_indices = None
    ngram_token_offsets = None
    if ngram_size is not None:
        assert ngram_eos_token_id is not None
        history = get_req_to_token_pool().get_ngram_context(state_indices)
        if history.shape[1] != ngram_size - 1:
            raise RuntimeError(
                "Qwen4 PLE N-gram cache has the wrong context width: "
                f"{history.shape[1]=} {ngram_size=}"
            )
        ngram_tokens = tokens.to(history.device)
        ngram_req_indices = req_indices.to(history.device)
        ngram_token_offsets = token_offsets.to(history.device)
        if use_decode_fast_path:
            # One token per decode row:
            # this view is the padded tensor the general path would materialize.
            padded = ngram_tokens.unsqueeze(1)
        else:
            padded = ngram_tokens.new_full(
                (sequence_count, row_width), ngram_eos_token_id
            )
            if processed_tokens:
                padded[ngram_req_indices, ngram_token_offsets] = torch.where(
                    valid_tokens.to(history.device),
                    ngram_tokens,
                    ngram_tokens.new_full((), ngram_eos_token_id),
                )
        ngram_context = torch.cat([history, padded], dim=1)

    return _PLEBatch(
        mode=mode,
        use_decode_fast_path=use_decode_fast_path,
        physical_tokens=physical_tokens,
        processed_tokens=processed_tokens,
        lengths=lengths,
        row_width=row_width,
        req_indices=req_indices,
        token_offsets=token_offsets,
        valid_tokens=valid_tokens,
        state_indices=state_indices,
        ngram_context=ngram_context,
        ngram_req_indices=ngram_req_indices,
        ngram_token_offsets=ngram_token_offsets,
        ngram_eos_token_id=ngram_eos_token_id,
    )


def _prepare_ple_decode_batch_on_host(
    input_ids: torch.Tensor,
    forward_batch: ForwardBatch,
    *,
    ngram_size: Optional[int],
    ngram_eos_token_id: Optional[int],
) -> _PLEBatch:
    """A decode batch on a Gaudi card, where the N-gram history is on the host and the layer's device part is
    ``Qwen4ExpPLELayer.decode_step``: one real token a request, every layout tensor on the host."""
    return _finish_ple_decode_read(
        _start_ple_decode_read(input_ids, forward_batch),
        ngram_size=ngram_size,
        ngram_eos_token_id=ngram_eos_token_id,
    )


# Pinned host landing buffers of the decode reads, by row count: allocated once (a pinned allocation holds the host
# ~3 ms while the card is busy).
_PLE_DECODE_READ_BUFFERS: dict = {}


def _start_ple_decode_read(input_ids: torch.Tensor, forward_batch: ForwardBatch) -> tuple:
    """Queue the copy of a Gaudi decode step's tokens (the previous step's samples) and its requests' state slots to
    the host, the step's only read of the card: one copy into a pinned buffer behind the work queued so far, and an
    event. What is queued after it (the step's first layers) does not hold the read up; ``_finish_ple_decode_read``
    waits for it."""
    if forward_batch.tbo_parent_token_range is not None:
        raise NotImplementedError("Qwen4 PLE is not compatible with two-batch overlap")
    tokens = input_ids.reshape(-1)
    count = tokens.shape[0]
    if _get_processed_token_count(forward_batch, count) != count:
        raise RuntimeError("a Qwen4 PLE decode step on Gaudi takes one real token a row")
    pool = get_req_to_token_pool()
    pool.ple_window_cache = None
    state_indices = _ple_decode_state_indices(
        forward_batch.req_pool_indices[:count],
        forward_batch.out_cache_loc,
        pool.req_index_to_mamba_index_mapping,
    )
    on_card = torch.stack([tokens.long(), state_indices])
    host = _PLE_DECODE_READ_BUFFERS.get(count)
    if host is None:
        host = _PLE_DECODE_READ_BUFFERS[count] = torch.empty((2, count), dtype=torch.long, pin_memory=True)
    host.copy_(on_card, non_blocking=True)
    done = torch.hpu.Event()
    done.record()
    return host, done, on_card


def _finish_ple_decode_read(
    read: tuple, *, ngram_size: Optional[int], ngram_eos_token_id: Optional[int]
) -> _PLEBatch:
    """The :class:`_PLEBatch` of a decode read once it is on the host."""
    host, done, _ = read
    done.synchronize()
    # A copy: the buffer takes the next step's read while this batch's history is committed.
    tokens, state_indices = host.clone().unbind(0)
    count = tokens.shape[0]
    rows = torch.arange(count, dtype=torch.long)
    offsets = torch.zeros(count, dtype=torch.long)
    ngram_context = None
    if ngram_size is not None:
        history = get_req_to_token_pool().get_ngram_context(state_indices)
        if history.shape[1] != ngram_size - 1:
            raise RuntimeError(
                "Qwen4 PLE N-gram cache has the wrong context width: "
                f"{history.shape[1]=} {ngram_size=}"
            )
        ngram_context = torch.cat([history, tokens.to(history.dtype).unsqueeze(1)], dim=1)
    return _PLEBatch(
        mode=ForwardMode.DECODE,
        use_decode_fast_path=False,
        physical_tokens=count,
        processed_tokens=count,
        lengths=torch.ones(count, dtype=torch.long),
        row_width=1,
        req_indices=rows,
        token_offsets=offsets,
        valid_tokens=torch.ones(count, dtype=torch.bool),
        state_indices=state_indices,
        ngram_context=ngram_context,
        ngram_req_indices=rows if ngram_size is not None else None,
        ngram_token_offsets=offsets if ngram_size is not None else None,
        ngram_eos_token_id=ngram_eos_token_id,
    )


def _prepare_ple_verify_batch_on_host(
    input_ids: torch.Tensor,
    forward_batch: ForwardBatch,
    *,
    ngram_size: Optional[int],
    ngram_eos_token_id: Optional[int],
) -> _PLEBatch:
    """:func:`_prepare_ple_decode_batch_on_host` for a verify of chains (``Qwen4ExpModel._replay_decode``): rows
    request-major, n a request, every row a decode row whose n-gram window is the request's history followed by its
    chain up to that row (``ngram_context`` [rows, ngram_size], what ``decode_rows`` hashes)."""
    tokens = input_ids.reshape(-1)
    rows = tokens.shape[0]
    requests = forward_batch.req_pool_indices.shape[0]
    width = int(forward_batch.spec_info.draft_token_num)
    if requests * width != rows:
        raise RuntimeError(f"a Gaudi verify takes {width} rows a request, got {rows} rows for {requests}")
    pool = get_req_to_token_pool()
    state_indices = _ple_decode_state_indices(
        forward_batch.req_pool_indices, None, pool.req_index_to_mamba_index_mapping
    )
    host = torch.cat([tokens.long(), state_indices]).cpu()
    tokens, state_indices = host[:rows], host[rows:]
    ngram_context = None
    if ngram_size is not None:
        history = pool.get_ngram_context(state_indices)
        if history.shape[1] != ngram_size - 1:
            raise RuntimeError(
                "Qwen4 PLE N-gram cache has the wrong context width: "
                f"{history.shape[1]=} {ngram_size=}"
            )
        chains = torch.cat([history, tokens.to(history.dtype).view(requests, width)], dim=1)
        ngram_context = chains.unfold(1, ngram_size, 1).reshape(rows, ngram_size).contiguous()
    request_rows = torch.arange(requests, dtype=torch.long).repeat_interleave(width)
    offsets = torch.arange(width, dtype=torch.long).repeat(requests)
    return _PLEBatch(
        mode=ForwardMode.TARGET_VERIFY,
        use_decode_fast_path=False,
        physical_tokens=rows,
        processed_tokens=rows,
        lengths=torch.full((requests,), width, dtype=torch.long),
        row_width=width,
        req_indices=request_rows,
        token_offsets=offsets,
        valid_tokens=torch.ones(rows, dtype=torch.bool),
        state_indices=state_indices,
        ngram_context=ngram_context,
        ngram_req_indices=request_rows if ngram_size is not None else None,
        ngram_token_offsets=offsets if ngram_size is not None else None,
        ngram_eos_token_id=ngram_eos_token_id,
    )


def _commit_ple_verify_history(batch: Optional[_PLEBatch]) -> None:
    """The n-gram history after each row of a Gaudi verify (the last ngram_size - 1 tokens of its window), for the
    backend's commit to keep the accepted step's (``_update_ple_state_after_mtp_verify``)."""
    if batch is None or batch.ngram_context is None:
        return
    requests = batch.lengths.shape[0]
    get_req_to_token_pool().set_ngram_intermediate_context(
        batch.ngram_context.view(requests, batch.row_width, -1)[:, :, 1:]
    )


def _ple_decode_state_indices(
    req_pool_indices: torch.Tensor,
    out_cache_loc: Optional[torch.Tensor],
    mamba_index_mapping: torch.Tensor,
) -> torch.Tensor:
    """The state-pool slot of each decode row's request; a padded row (cache slot 0) maps to the reserved slot 0,
    as ``_prepare_ple_batch`` maps it. Tensors only."""
    state_indices = mamba_index_mapping.index_select(0, req_pool_indices.long()).long()
    if out_cache_loc is None:
        return state_indices
    return torch.where(
        out_cache_loc[: state_indices.shape[0]].ne(0), state_indices, torch.zeros_like(state_indices)
    )


def _commit_ple_batch(batch: Optional[_PLEBatch], forward_batch: ForwardBatch) -> None:
    """Commit the shared N-gram history after every PLE layer consumed it."""

    if batch is None or batch.ngram_context is None or not batch.processed_tokens:
        return

    pool = get_req_to_token_pool()
    context = batch.ngram_context
    context_len = context.shape[1] - batch.row_width
    if batch.mode.is_target_verify():
        step_contexts = context.unfold(1, context_len, 1)[:, 1:]
        valid_steps = batch.valid_tokens.to(context.device).reshape(
            batch.lengths.shape[0], batch.row_width
        )
        pool.set_ngram_intermediate_context(
            torch.where(
                valid_steps.unsqueeze(-1),
                step_contexts,
                torch.full_like(step_contexts, batch.ngram_eos_token_id),
            )
        )
        return

    if batch.use_decode_fast_path:
        # Decode advances every two-token history by exactly one column.  Slicing
        # preserves the int64 values while avoiding arange + gather launches.
        next_context = context[:, batch.row_width :]
        pool.set_ngram_context(batch.state_indices, next_context)
        track = _ple_track_targets(forward_batch, batch)
        if track is not None:
            track_indices, _ = track
            pool.set_ngram_context(track_indices, next_context)
        return

    context_cols = torch.arange(context_len, device=context.device, dtype=torch.long)
    next_context = context.gather(
        1, batch.lengths.to(context.device).unsqueeze(1) + context_cols.unsqueeze(0)
    )
    pool.set_ngram_context(batch.state_indices, next_context)

    track = _ple_track_targets(forward_batch, batch)
    if track is not None:
        track_indices, track_offsets = track
        pool.set_ngram_context(
            track_indices,
            context.gather(
                1,
                track_offsets.to(context.device).unsqueeze(1)
                + context_cols.unsqueeze(0),
            ),
        )


def _ple_track_targets(
    forward_batch: ForwardBatch, batch: _PLEBatch
) -> Optional[Tuple[torch.Tensor, torch.Tensor]]:
    """Destination slots and gather offsets for the extra-buffer track snapshot.

    With extra_buffer the radix tree caches the ping-pong track slot,
    not the working slot.
    Both PLE side states are laid out [incoming_state | chunk tokens],
    so the boundary value is the state's own gather at a smaller offset;
    callers differ only in tensor rank, hence offsets rather than a gather.
    Masked-off rows route to reserved slot 0, so the shape stays graph-capturable.
    None when tracking is inactive or its metadata is absent.
    """
    track_indices = forward_batch.mamba_track_indices
    track_mask = forward_batch.mamba_track_mask
    if track_indices is None or track_mask is None:
        return None

    if (
        batch.mode.is_decode()
        and forward_batch.mamba_track_mask_cpu is not None
        and not any(forward_batch.mamba_track_mask_cpu)
    ):
        # A decode step with no row on the track grid writes nothing (most steps).
        return None

    rows = batch.lengths.shape[0]
    track_indices = track_indices[:rows]
    dst = torch.where(track_mask[:rows], track_indices, torch.zeros_like(track_indices))

    if batch.mode.is_decode():
        # One token per step, so the boundary offset is the current one. Decode never
        # carries mamba_track_seqlens, so this path must not consult it.
        return dst, batch.lengths

    aligned = forward_batch.mamba_track_aligned_lens()
    if aligned is None:
        return None

    return dst, aligned[:rows].clamp(min=0).minimum(batch.lengths)


def _pad_token_rows(x: torch.Tensor, total_tokens: int) -> torch.Tensor:
    if x.shape[0] == total_tokens:
        return x
    out = x.new_zeros((total_tokens, *x.shape[1:]))
    out[: x.shape[0]] = x
    return out


def _use_attn_tp_ngram() -> bool:
    return is_dp_attention_enabled() and envs.SGLANG_USE_ATTN_TP_NGRAM.get()


class Qwen4ExpPLEGroupedNorm(nn.Module):
    def __init__(
        self,
        hidden_size: int,
        eps: float = 1e-6,
        group_size: Optional[int] = None,
    ) -> None:
        super().__init__()
        if group_size is not None and hidden_size % group_size != 0:
            raise ValueError(
                f"hidden_size ({hidden_size}) must be divisible by group_size ({group_size})"
            )
        self.eps = eps
        self.group_size = group_size
        self.weight = nn.Parameter(torch.zeros(hidden_size))
        # The JIT kernel requires group_size to be a multiple of 512; this is
        # init-static, so resolve it once here (device/dtype stay per-call).
        effective_group_size = group_size if group_size is not None else hidden_size
        self._jit_group_size = (
            effective_group_size if effective_group_size % 512 == 0 else None
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if (
            self._jit_group_size is not None
            and x.is_cuda
            and x.dtype in (torch.bfloat16, torch.float16)
        ):
            from sglang.kernels.ops.layernorm.grouped_gemma_rmsnorm import (
                grouped_gemma_rmsnorm,
            )

            return grouped_gemma_rmsnorm(x, self.weight, self._jit_group_size, self.eps)
        compute_dtype = x.dtype
        x_float = x.float()
        if self.group_size is None:
            variance = x_float.pow(2).mean(dim=-1, keepdim=True)
        else:
            group_shape = x_float.shape[:-1] + (-1, self.group_size)
            variance = x_float.reshape(group_shape).pow(2).mean(dim=-1, keepdim=True)
            variance = variance.expand(group_shape).reshape_as(x_float)
        x_norm = x_float * torch.rsqrt(variance + self.eps)
        weight = self.weight.float() + 1.0
        return (x_norm * weight).to(compute_dtype)


class Qwen4ExpNGramEmbedding(nn.Module):
    def __init__(
        self,
        config: Qwen4ExpTextConfig,
        embedding_dim: int,
        ple_layer_index: int = 0,
        quant_config: Optional[QuantizationConfig] = None,
        prefix: str = "",
    ) -> None:
        super().__init__()
        self.config = config
        self.ngram_embed_dim = int(embedding_dim)
        self.ngram_size = int(config.ngram_size)
        self.heads_per_ngram = int(config.heads_per_ngram)
        self.ngram_heads = (self.ngram_size - 1) * self.heads_per_ngram
        self.ple_layer_index = int(ple_layer_index)
        self.unigram_vocab_size = int(config.vocab_size)
        if self.ngram_size < 2:
            raise ValueError(f"ngram_size must be >= 2, got {self.ngram_size}")
        if self.heads_per_ngram <= 0:
            raise ValueError(f"heads_per_ngram must be > 0, got {self.heads_per_ngram}")
        if self.ngram_embed_dim % self.ngram_heads != 0:
            raise ValueError(
                "ple_embed_dim must be divisible by total ngram heads: "
                f"{self.ngram_embed_dim} % {self.ngram_heads} != 0"
            )
        self.ngram_vocab_size_base = int(config.ngram_vocab_size_base)
        if self.ngram_vocab_size_base <= 0:
            raise ValueError("ngram_vocab_size_base must be > 0")
        self.make_ngram_vocab_size_divisible_by = int(
            config.make_ngram_vocab_size_divisible_by
        )
        self.head_dim_per_ngram = self.ngram_embed_dim // self.ngram_heads
        self.eos_token_id = int(config.eos_token_id)
        self.enable_ple_fusion = envs.SGLANG_ENABLE_QWEN4_PLE_FUSION.get()
        self._host_hash_tables = None
        self._host_decode_tables = None

        self.register_buffer(
            "layer_multipliers",
            self._build_layer_multipliers(self.ngram_size),
            persistent=True,
        )
        head_vocab_sizes, head_offsets, total_vocab_size = (
            self._build_head_vocab_and_offsets()
        )
        self.register_buffer(
            "ngram_heads_vocab_sizes",
            torch.tensor(head_vocab_sizes, dtype=torch.long),
            persistent=True,
        )
        self.register_buffer(
            "ngram_heads_offsets",
            torch.tensor(head_offsets, dtype=torch.long),
            persistent=True,
        )
        padded_vocab_size = (
            (total_vocab_size + self.make_ngram_vocab_size_divisible_by - 1)
            // self.make_ngram_vocab_size_divisible_by
        ) * self.make_ngram_vocab_size_divisible_by
        self.use_attn_tp_ngram = _use_attn_tp_ngram()
        self.gather_dp_tokens = (
            is_dp_attention_enabled()
            and get_parallel().attn_dp_size > 1
            and not self.use_attn_tp_ngram
        )
        ngram_prefix = f"{prefix}.ngram_embedding" if prefix else "ngram_embedding"
        offload_embedding = bool(config.ple_offload_embedding)
        # Offload only needs this embedding's metadata: build it on meta so the
        # shard is never allocated on the device.
        with torch.device("meta") if offload_embedding else nullcontext():
            ngram_embedding = VocabParallelEmbedding(
                padded_vocab_size,
                self.head_dim_per_ngram,
                params_dtype=(
                    torch.float8_e4m3fn
                    if _ple_table_is_fp8(config, quant_config, ngram_prefix)
                    else torch.bfloat16
                ),
                output_dtype=torch.bfloat16,
                use_attn_tp_group=self.use_attn_tp_ngram,
            )
        # weight_scale stays a real device tensor.
        ngram_embedding.register_buffer(
            "weight_scale", torch.ones(1, dtype=torch.bfloat16), persistent=True
        )
        if offload_embedding:
            ngram_embedding = Qwen4ExpPinnedHostEmbedding(
                ngram_embedding,
                backend=getattr(config, "ple_offload_backend", "pinned"),
                table_dir=getattr(config, "ple_offload_dir", None),
            )
        self.ngram_embedding = ngram_embedding

    def _build_layer_multipliers(self, size: int) -> torch.Tensor:
        return torch.tensor(
            ple_layer_multipliers(
                seed=int(getattr(self.config, "seed", 1234)),
                unigram_vocab_size=self.unigram_vocab_size,
                ple_layer_index=self.ple_layer_index,
                size=size,
            ),
            dtype=torch.long,
        )

    def _build_head_vocab_and_offsets(self):
        sizes = ple_head_vocab_sizes(
            ngram_vocab_size_base=self.ngram_vocab_size_base,
            first_head=self.ple_layer_index * self.ngram_heads,
            num_heads=self.ngram_heads,
        )
        offsets = [sum(sizes[:head_idx]) for head_idx in range(len(sizes))]
        return sizes, offsets, sum(sizes)

    def _embed_ngram_ids(
        self,
        ngram_ids: torch.Tensor,
        forward_batch: ForwardBatch,
        physical_tokens: int,
    ) -> torch.Tensor:
        lookup_ids, semantic_tokens = self._prepare_embedding_lookup(
            ngram_ids, forward_batch, physical_tokens
        )
        if not isinstance(self.ngram_embedding, Qwen4ExpPinnedHostEmbedding):
            lookup_ids = lookup_ids.to(self.ngram_embedding.weight.device)
        embeddings = self.ngram_embedding(lookup_ids)
        embeddings = embeddings * self.ngram_embedding.weight_scale
        return self._finish_embedding_lookup(
            embeddings, semantic_tokens, forward_batch, physical_tokens
        )

    def _prepare_embedding_lookup(
        self,
        ngram_ids: torch.Tensor,
        forward_batch: ForwardBatch,
        physical_tokens: int,
    ) -> Tuple[torch.Tensor, int]:
        semantic_tokens = ngram_ids.shape[0]
        if not self.gather_dp_tokens:
            return ngram_ids, semantic_tokens

        padded_ngram_ids = _pad_token_rows(ngram_ids, physical_tokens)
        global_tokens = forward_batch.global_dp_buffer_len
        if global_tokens is None:
            raise RuntimeError(
                "global-TP Qwen4 N-gram lookup under DP attention requires a "
                "DP token layout; set SGLANG_USE_ATTN_TP_NGRAM=1 to shard the "
                "table within each attention-TP group"
            )

        global_ngram_ids = ngram_ids.new_empty((global_tokens, *ngram_ids.shape[1:]))
        dp_gather_replicate(
            global_ngram_ids, padded_ngram_ids.contiguous(), forward_batch
        )
        return global_ngram_ids, semantic_tokens

    def _finish_embedding_lookup(
        self,
        embeddings: torch.Tensor,
        semantic_tokens: int,
        forward_batch: ForwardBatch,
        physical_tokens: int,
    ) -> torch.Tensor:
        if not self.gather_dp_tokens:
            return embeddings
        local_embeddings = embeddings.new_empty(
            (physical_tokens, *embeddings.shape[1:])
        )
        dp_scatter(local_embeddings, embeddings.contiguous(), forward_batch)
        return local_embeddings[:semantic_tokens]

    def _hash_tables(
        self, device: torch.device
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """(layer_multipliers, head vocab sizes, head offsets) on the contexts' device."""
        if device == self.layer_multipliers.device:
            return (
                self.layer_multipliers,
                self.ngram_heads_vocab_sizes,
                self.ngram_heads_offsets,
            )
        # Contexts on the host with the module on a Gaudi card (NGramPool). Copied at
        # the first forward: the checkpoint loads into the buffers after construction.
        if self._host_hash_tables is None:
            self._host_hash_tables = (
                self.layer_multipliers.to(device),
                self.ngram_heads_vocab_sizes.to(device),
                self.ngram_heads_offsets.to(device),
            )
        return self._host_hash_tables

    def _hash_contexts(
        self, contexts: torch.Tensor, *, decode_sized: bool = False
    ) -> torch.Tensor:
        contexts = contexts.to(torch.long)
        layer_multipliers, heads_vocab_sizes, heads_offsets = self._hash_tables(
            contexts.device
        )
        if self.enable_ple_fusion and decode_sized:
            from sglang.kernels.ops.embeddings.qwen4_ngram import (
                can_fuse_qwen4_ngram_hash,
                fused_qwen4_ngram_hash,
            )

            if can_fuse_qwen4_ngram_hash(
                contexts,
                self.layer_multipliers,
                self.ngram_heads_vocab_sizes,
                self.ngram_heads_offsets,
            ):
                return fused_qwen4_ngram_hash(
                    contexts,
                    self.layer_multipliers,
                    self.ngram_heads_vocab_sizes,
                    self.ngram_heads_offsets,
                    self.eos_token_id,
                )

        pool = get_req_to_token_pool()
        cached = pool.ple_window_cache
        if cached is not None and cached[1] is contexts and cached[2] is not None:
            shifted_tokens = cached[2]
            assert len(shifted_tokens) == self.ngram_size
        else:
            shifted_tokens = [contexts]
            for shift in range(1, self.ngram_size):
                shifted_tokens.append(self._shift_right_ignore_eos(contexts, shift))
            if cached is not None and cached[1] is contexts:
                pool.ple_window_cache = (cached[0], contexts, shifted_tokens)

        blocks = []
        for ngram in range(2, self.ngram_size + 1):
            ngram_idx = ngram - 2
            start_idx = ngram_idx * self.heads_per_ngram
            end_idx = start_idx + self.heads_per_ngram
            mix = shifted_tokens[0] * layer_multipliers[0]
            for pos in range(1, ngram):
                mix = torch.bitwise_xor(
                    mix, shifted_tokens[pos] * layer_multipliers[pos]
                )
            head_vocab_sizes = heads_vocab_sizes[start_idx:end_idx]
            head_offsets = heads_offsets[start_idx:end_idx]
            ngram_ids = torch.remainder(
                mix[:, -1:].unsqueeze(-1), head_vocab_sizes.view(1, 1, -1)
            )
            ngram_ids = ngram_ids + head_offsets.view(1, 1, -1)
            blocks.append(ngram_ids[:, 0])
        return torch.cat(blocks, dim=-1)

    def _shift_right_ignore_eos(self, tensor: torch.Tensor, n: int) -> torch.Tensor:
        if n == 0:
            return tensor
        batch_size, seq_len = tensor.shape
        idx = torch.arange(seq_len, device=tensor.device, dtype=torch.long)
        eos_mask = tensor == self.eos_token_id
        eos_pos = torch.where(eos_mask, idx, -1)
        prev_eos_inclusive = torch.cummax(eos_pos, dim=1).values
        prev_eos = torch.cat(
            [eos_pos.new_full((batch_size, 1), -1), prev_eos_inclusive[:, :-1]],
            dim=1,
        )
        segment_start = prev_eos + 1
        pos_in_segment = idx.unsqueeze(0) - segment_start
        src_idx = idx - n
        gather_idx = torch.clamp(src_idx, min=0).unsqueeze(0).expand(batch_size, -1)
        shifted = tensor.gather(dim=1, index=gather_idx)
        valid_mask = (pos_in_segment >= n) & (src_idx.unsqueeze(0) >= 0)
        return torch.where(valid_mask, shifted, tensor.new_full((), self.eos_token_id))

    def forward_idle(self, forward_batch: ForwardBatch) -> None:
        if not self.gather_dp_tokens:
            return
        input_ids = forward_batch.input_ids.reshape(-1)
        dummy_ids = input_ids.new_zeros((input_ids.shape[0], self.ngram_heads))
        self._embed_ngram_ids(dummy_ids, forward_batch, input_ids.shape[0])

    def forward(
        self,
        batch: _PLEBatch,
        forward_batch: ForwardBatch,
    ) -> torch.Tensor:
        ngram_ids = self.compute_ngram_ids(batch)
        embeddings = self._embed_ngram_ids(
            ngram_ids, forward_batch, batch.physical_tokens
        )
        return embeddings.flatten(start_dim=-2)

    def decode_rows(self, batch: _PLEBatch, out: torch.Tensor) -> torch.Tensor:
        """``forward`` for a Gaudi decode step, whose history (``batch.ngram_context``, [rows, ngram_size]) is on the
        host: the hash of each row's last n-gram in numpy (:func:`_decode_ngram_ids_on_host`) and the rows gathered
        from the host table straight into a card-mapped buffer, returned for the step's program to copy into ``out``
        on its own stream (``ProgramReplay.prepare``). This is on the critical path between two steps; copied by torch
        instead, the rows reached the program ~0.4 ms late."""
        table = self.ngram_embedding
        if not isinstance(table, Qwen4ExpPinnedHostEmbedding) or table.tp_size != 1:
            raise NotImplementedError("the host decode gather reads one whole host table (one card)")
        if self._host_decode_tables is None:
            multipliers, sizes, offsets = self._hash_tables(torch.device("cpu"))
            scale = table.weight_scale
            self._host_decode_tables = (
                multipliers.numpy().astype(np.int64),
                sizes.numpy().astype(np.int64),
                offsets.numpy().astype(np.int64),
                # A BF16 table's scale is one: its rows go to the card as gathered.
                None if bool((scale == 1).all()) else scale,
                {},
            )
        multipliers, sizes, offsets, scale, staging = self._host_decode_tables
        ids = _decode_ngram_ids_on_host(
            batch.ngram_context.numpy(), multipliers, sizes, offsets,
            eos_token_id=self.eos_token_id, heads_per_ngram=self.heads_per_ngram,
        )
        weight = table.weight.data
        shape = (ids.shape[0], ids.shape[1] * weight.shape[1])
        if tuple(out.shape) != shape or out.dtype != torch.bfloat16:
            raise RuntimeError(f"n-gram rows {shape} do not fit the step's buffer {tuple(out.shape)} {out.dtype}")
        # Two host buffers a shape in turn: one is refilled only after the step that copied from it is done (the
        # step in between waited for its own tokens behind it).
        ring = staging.get(ids.shape)
        if ring is None:
            ring = staging[ids.shape] = [
                _card_mapped_host_buffer((ids.size, weight.shape[1]), torch.bfloat16) for _ in range(2)
            ]
        ring.append(ring.pop(0))
        host = ring[0]
        index = torch.from_numpy(ids).view(-1)
        if weight.dtype == torch.bfloat16:
            torch.index_select(weight, 0, index, out=host)
        else:
            host.copy_(weight.index_select(0, index))
        if scale is not None:
            raise NotImplementedError("the Gaudi decode n-gram rows come from a BF16 table")
        return host.view(shape)

    def compute_ngram_ids(self, batch: _PLEBatch) -> torch.Tensor:
        assert batch.ngram_context is not None
        pool = get_req_to_token_pool()
        cached = pool.ple_window_cache
        if cached is not None and cached[0] is batch:
            contexts = cached[1]
        else:
            if batch.use_decode_fast_path:
                contexts = batch.ngram_context
            else:
                contexts = batch.ngram_context.unfold(1, self.ngram_size, 1)[
                    batch.ngram_req_indices, batch.ngram_token_offsets
                ]
            contexts = contexts.to(torch.long)
            pool.ple_window_cache = (batch, contexts, None)
        return self._hash_contexts(
            contexts,
            decode_sized=batch.mode.is_decode() or batch.mode.is_target_verify(),
        )


# Host memory mapped for the card's DMA, kept for the life of the process.
_CARD_MAPPED_REGIONS: list = []


def _card_mapped_host_buffer(shape: tuple, dtype: torch.dtype) -> torch.Tensor:
    """A host tensor the card's DMA reads (a step program's host copy, ``ProgramReplay.prepare``): page-aligned
    anonymous memory mapped once with ``synHostMap``. A torch pinned tensor is not mapped for Synapse's own copies:
    a copy from one stopped the card."""
    import mmap

    from sglang.srt.hardware_backend.hpu._native_moe import host_map

    nbytes = math.prod(shape) * dtype.itemsize
    region = mmap.mmap(-1, nbytes)
    tensor = torch.frombuffer(region, dtype=torch.uint8).view(dtype).view(shape)
    host_map(0, tensor.data_ptr(), nbytes)
    _CARD_MAPPED_REGIONS.append(region)
    return tensor


def _decode_ngram_ids_on_host(
    contexts: np.ndarray,
    multipliers: np.ndarray,
    head_vocab_sizes: np.ndarray,
    head_offsets: np.ndarray,
    *,
    eos_token_id: int,
    heads_per_ngram: int,
) -> np.ndarray:
    """``Qwen4ExpNGramEmbedding._hash_contexts`` of decode rows, in numpy: ``contexts`` [rows, ngram_size] int64 (the
    history, then the row's token) -> the table rows of its last n-grams [rows, (ngram_size - 1) * heads_per_ngram].

    The token ``s`` back from the last is that history token while no EOS lies between them (inclusive of it), else
    EOS (``_shift_right_ignore_eos`` at the last position). int64 products wrap and ``remainder`` takes the divisor's
    sign in numpy as in torch, so the ids are the same."""
    ngram_size = contexts.shape[1]
    shifted = contexts[:, -1]
    mix = shifted * multipliers[0]
    valid = np.ones(contexts.shape[0], dtype=bool)
    blocks = []
    for shift in range(1, ngram_size):
        previous = contexts[:, -1 - shift]
        valid &= previous != eos_token_id
        mix = np.bitwise_xor(mix, np.where(valid, previous, eos_token_id) * multipliers[shift])
        heads = slice((shift - 1) * heads_per_ngram, shift * heads_per_ngram)
        blocks.append(np.remainder(mix[:, None], head_vocab_sizes[heads]) + head_offsets[heads])
    return np.concatenate(blocks, axis=1)


@triton.jit
def _gather_ple_embedding_from_pinned_kernel(
    weight_ptr,
    ids_ptr,
    output_ptr,
    embedding_dim,
    tp_vocab_start,
    tp_vocab_end,
    is_fp8: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    row_id = tl.program_id(0)
    global_idx = tl.load(ids_ptr + row_id)
    in_range = (global_idx >= tp_vocab_start) & (global_idx < tp_vocab_end)
    local_idx = tl.where(in_range, global_idx - tp_vocab_start, 0)
    offsets = tl.arange(0, BLOCK_D)
    mask = offsets < embedding_dim
    if is_fp8:
        weight_ptr = weight_ptr.to(tl.int64).to(tl.pointer_type(tl.float8e4nv))
    else:
        weight_ptr = weight_ptr.to(tl.int64).to(tl.pointer_type(tl.bfloat16))
    values = tl.load(
        weight_ptr + local_idx * embedding_dim + offsets,
        mask=mask,
        other=0.0,
    ).to(tl.bfloat16)
    tl.store(
        output_ptr + row_id * embedding_dim + offsets,
        tl.where(in_range, values, 0.0),
        mask=mask,
    )


class Qwen4ExpPinnedHostEmbedding(VocabParallelEmbedding):
    """PLE table read directly from host memory (pinned, or a file-backed mmap).

    The table stays in its checkpoint storage dtype (fp8 with a per-tensor
    weight_scale for fp8 checkpoints, bf16 otherwise); gathers emit bf16.

    The source weight may be on the meta device; only its metadata is used.
    """

    _COPIED_ATTRIBUTES = (
        "quant_config",
        "enable_tp",
        "use_attn_tp_group",
        "tp_size",
        "num_embeddings",
        "org_vocab_size",
        "padding_size",
        "num_added_embeddings",
        "use_presharded_weights",
        "org_vocab_size_padded",
        "num_embeddings_padded",
        "shard_indices",
        "embedding_dim",
        "num_embeddings_per_partition",
        "num_org_embeddings_per_partition",
        "num_added_embeddings_per_partition",
    )

    def __init__(
        self,
        embedding: VocabParallelEmbedding,
        *,
        backend: str = "pinned",
        table_dir: Optional[str] = None,
    ) -> None:
        nn.Module.__init__(self)
        if not isinstance(embedding.quant_method, UnquantizedEmbeddingMethod):
            raise NotImplementedError(
                "PLE embedding offload requires an unquantized embedding table"
            )
        if embedding.weight.dtype not in (torch.bfloat16, torch.float8_e4m3fn):
            raise TypeError(
                "PLE embedding offload requires bfloat16 or fp8 weights, got "
                f"{embedding.weight.dtype}"
            )
        if embedding.num_added_embeddings:
            raise NotImplementedError(
                "PLE embedding offload does not support added vocabulary rows"
            )
        for name in self._COPIED_ATTRIBUTES:
            setattr(self, name, getattr(embedding, name))
        # The unquantized CUDA post-load hook is a no-op. Exclude this CPU-only
        # table so the generic loader does not stage it back to GPU unnecessarily.
        self.quant_method = None

        source_weight = embedding.weight
        host_table = allocate_ple_host_table(
            shape=source_weight.shape,
            dtype=source_weight.dtype,
            backend=backend,
            table_dir=table_dir,
            # Each TP rank holds a different vocabulary shard of the same shape.
            tag=(
                f"rows{self.shard_indices.org_vocab_start_index}"
                f"-{self.shard_indices.org_vocab_end_index}"
            ),
        )
        # Only the file backend has anything to prefetch (rows live on storage).
        self._file_prefetcher = make_ple_file_prefetcher(host_table)
        # ... and only it needs its resident set bounded: a fault maps a whole
        # folio, so the mapping would otherwise creep towards the full table.
        self._file_rss_trimmer = make_ple_file_rss_trimmer(host_table)
        cpu_weight = nn.Parameter(host_table, requires_grad=False)
        for name, value in vars(source_weight).items():
            setattr(cpu_weight, name, value)
        cpu_weight.weight_loader = self.weight_loader
        self.register_parameter("weight", cpu_weight)
        # The scale is tiny; keep it with the model instead of offloading it
        # with the table.
        self.register_buffer("weight_scale", embedding.weight_scale, persistent=True)
        del embedding.weight
        self._block_d = triton.next_power_of_2(self.embedding_dim)

    def allocate_output(
        self, shape: Tuple[int, ...], device: torch.device
    ) -> torch.Tensor:
        allocation_context = nullcontext()
        if self.tp_size > 1:
            allocation_context = use_symmetric_memory(
                get_parallel().tp_group, disabled=not is_allocation_symmetric()
            )
        with allocation_context, torch.inference_mode(False):
            # The gather kernel emits bf16 rows regardless of the table dtype.
            return torch.empty(shape, dtype=torch.bfloat16, device=device)

    def gather(
        self, input_ids: torch.Tensor, out: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        expected_shape = (*input_ids.shape, self.embedding_dim)
        # The model's device; the ids are on the host when the hash ran there.
        device = self.weight_scale.device
        if out is None:
            output = self.allocate_output(expected_shape, device)
        else:
            if tuple(out.shape) != expected_shape:
                raise ValueError(
                    f"invalid PLE prefetch output shape: {tuple(out.shape)} != "
                    f"{expected_shape}"
                )
            if out.dtype != torch.bfloat16 or out.device != device:
                raise ValueError(
                    "PLE prefetch output must be bfloat16 on the model device"
                )
            output = out

        flat_ids = input_ids.reshape(-1).long()
        if flat_ids.numel():
            if self._file_prefetcher is not None:
                self._file_prefetcher.enqueue(
                    flat_ids,
                    vocab_start=self.shard_indices.org_vocab_start_index,
                    vocab_end=self.shard_indices.org_vocab_end_index,
                )
            if flat_ids.is_cuda:
                _gather_ple_embedding_from_pinned_kernel[(flat_ids.numel(),)](
                    self.weight.data_ptr(),
                    flat_ids,
                    output,
                    embedding_dim=self.embedding_dim,
                    tp_vocab_start=self.shard_indices.org_vocab_start_index,
                    tp_vocab_end=self.shard_indices.org_vocab_end_index,
                    is_fp8=self.weight.dtype == torch.float8_e4m3fn,
                    BLOCK_D=self._block_d,
                )
            else:
                # No kernel reads host memory from a Gaudi card: the rows are gathered
                # on the host and only they go to the card.
                rows = gather_ple_rows_on_host(
                    self.weight.data,
                    input_ids,
                    vocab_start=self.shard_indices.org_vocab_start_index,
                    vocab_end=self.shard_indices.org_vocab_end_index,
                )
                output.copy_(rows)
        return output

    def reduce(self, output: torch.Tensor) -> torch.Tensor:
        if self.tp_size > 1 and not get_attn_tp_context().input_scattered:
            if self.use_attn_tp_group:
                return attn_tp_all_reduce(output)
            return tensor_model_parallel_all_reduce(output)
        return output

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        return self.reduce(self.gather(input_ids))


class Qwen4ExpPLELayer(nn.Module):
    def __init__(
        self,
        config: Qwen4ExpTextConfig,
        quant_config: Optional[QuantizationConfig] = None,
        prefix: str = "",
        layer_id: Optional[int] = None,
        ple_layer_index: int = 0,
    ) -> None:
        super().__init__()
        self.layer_id = layer_id
        self.hidden_size = config.hidden_size
        self.ple_embed_dim = config.ple_embed_dim
        self.conv_kernel_size = config.ple_conv_kernel_size
        self.hc_count = config.hc_count
        self.hc_hidden_size = self.hidden_size * self.hc_count
        self.ple_embedding = Qwen4ExpNGramEmbedding(
            config,
            self.ple_embed_dim,
            ple_layer_index=ple_layer_index,
            quant_config=quant_config,
            prefix=f"{prefix}.ple_embedding" if prefix else "ple_embedding",
        )
        self.short_conv_dilation = self.ple_embedding.ngram_size
        self.short_conv_state_len = (
            self.conv_kernel_size - 1
        ) * self.short_conv_dilation
        self.conv_channels = self.hc_hidden_size
        self.key_proj = ReplicatedLinear(
            self.ple_embed_dim,
            self.conv_channels,
            bias=False,
            quant_config=quant_config,
            prefix=f"{prefix}.key_proj",
        )
        self.value_proj = ReplicatedLinear(
            self.ple_embed_dim,
            self.hidden_size,
            bias=False,
            quant_config=quant_config,
            prefix=f"{prefix}.value_proj",
        )
        norm_hidden = self.hc_hidden_size
        norm_group = self.hidden_size
        self.norm_key = Qwen4ExpPLEGroupedNorm(
            norm_hidden,
            eps=config.rms_norm_eps,
            group_size=norm_group,
        )
        self.norm_query = Qwen4ExpPLEGroupedNorm(
            norm_hidden,
            eps=config.rms_norm_eps,
            group_size=norm_group,
        )
        self.norm_conv = Qwen4ExpPLEGroupedNorm(
            norm_hidden,
            eps=config.rms_norm_eps,
            group_size=norm_group,
        )
        self.conv1d = nn.Conv1d(
            in_channels=self.conv_channels,
            out_channels=self.conv_channels,
            kernel_size=self.conv_kernel_size,
            groups=self.conv_channels,
            padding=(self.conv_kernel_size - 1) * self.short_conv_dilation,
            dilation=self.short_conv_dilation,
            bias=False,
        )
        nn.init.zeros_(self.conv1d.weight)
        # The prefetch overlaps a CUDA stream with the preceding layer; elsewhere the
        # offloaded rows are gathered where the layer consumes them.
        self._prefetch_stream = (
            torch.cuda.Stream()
            if config.ple_offload_embedding and torch.cuda.is_available()
            else None
        )
        self._graph_prefetch_buffers = {}
        self._eager_prefetch_buffer = None
        self._prefetch_state = None

    def _apply_ple_norm(self, norm: nn.Module, x: torch.Tensor) -> torch.Tensor:
        y = norm(x.flatten(-2, -1))
        return y.unflatten(-1, (self.hc_count, self.hidden_size))

    def _short_conv(
        self,
        x: torch.Tensor,
        forward_batch: ForwardBatch,
        batch: _PLEBatch,
    ) -> torch.Tensor:
        if x.shape[0] == 0:
            return x
        pool = get_req_to_token_pool()
        conv_state = pool.short_conv_layer_cache(self.layer_id)

        if batch.use_decode_fast_path:
            # With row_width=1 the padded/transpose path is x.unsqueeze(-1),
            # and each state boundary is a one-column shift; conv and SiLU stay native.
            from sglang.kernels.ops.mamba.qwen4_short_conv import (
                can_fuse_qwen4_short_conv_state,
                fused_qwen4_short_conv_state,
            )

            fused_state = can_fuse_qwen4_short_conv_state(
                conv_state, batch.state_indices, x
            )
            if fused_state:
                conv_input = fused_qwen4_short_conv_state(
                    conv_state, batch.state_indices, x
                )
            else:
                state = conv_state.index_select(0, batch.state_indices).to(
                    dtype=x.dtype
                )
                conv_input = torch.cat([state, x.unsqueeze(-1)], dim=-1)
            conv_output = F.conv1d(
                conv_input,
                self.conv1d.weight.to(dtype=x.dtype),
                bias=None,
                dilation=self.short_conv_dilation,
                groups=self.conv_channels,
            ).squeeze(-1)
            next_state = conv_input[:, :, batch.row_width :]
            if not fused_state:
                conv_state[batch.state_indices] = next_state.to(dtype=conv_state.dtype)

            track = _ple_track_targets(forward_batch, batch)
            if track is not None:
                track_indices, _ = track
                conv_state[track_indices] = next_state.to(dtype=conv_state.dtype)
            return F.silu(conv_output)

        state = conv_state.index_select(0, batch.state_indices).to(dtype=x.dtype)
        padded_seq = x.new_zeros(
            (batch.lengths.shape[0], batch.row_width, self.conv_channels)
        )
        padded_seq[batch.req_indices, batch.token_offsets] = x
        conv_input = torch.cat([state, padded_seq.transpose(1, 2)], dim=-1)
        conv_output = F.conv1d(
            conv_input,
            self.conv1d.weight.to(dtype=x.dtype),
            bias=None,
            dilation=self.short_conv_dilation,
            groups=self.conv_channels,
        ).transpose(1, 2)

        if batch.mode.is_target_verify():
            intermediate_cache = pool.short_conv_layer_intermediate_cache(self.layer_id)
            if intermediate_cache is not None:
                if self.short_conv_state_len:
                    intermediate_state = (
                        conv_input.unfold(2, self.short_conv_state_len, 1)[
                            :, :, 1 : batch.row_width + 1
                        ]
                        .permute(0, 2, 1, 3)
                        .contiguous()
                    )
                else:
                    intermediate_state = x.new_empty(
                        (
                            batch.lengths.shape[0],
                            batch.row_width,
                            self.conv_channels,
                            0,
                        )
                    )
                valid_steps = batch.valid_tokens.reshape(
                    batch.lengths.shape[0], batch.row_width, 1, 1
                )
                intermediate_state = torch.where(
                    valid_steps,
                    intermediate_state,
                    torch.zeros_like(intermediate_state),
                )
                intermediate_cache[: batch.lengths.shape[0], : batch.row_width].copy_(
                    intermediate_state.to(dtype=intermediate_cache.dtype)
                )
        else:
            state_cols = torch.arange(
                self.short_conv_state_len, device=x.device, dtype=torch.long
            )

            def _gather_at(offsets: torch.Tensor) -> torch.Tensor:
                return conv_input.gather(
                    2,
                    (offsets.unsqueeze(1) + state_cols.unsqueeze(0))
                    .unsqueeze(1)
                    .expand(-1, self.conv_channels, -1),
                )

            next_state = _gather_at(batch.lengths)
            conv_state[batch.state_indices] = next_state.to(dtype=conv_state.dtype)

            # Same boundary mamba uses, into the slot the radix tree reads.
            track = _ple_track_targets(forward_batch, batch)
            if track is not None:
                track_indices, track_offsets = track
                conv_state[track_indices] = _gather_at(track_offsets).to(
                    dtype=conv_state.dtype
                )

        return F.silu(conv_output[batch.req_indices, batch.token_offsets])

    def forward_idle(self, forward_batch: ForwardBatch) -> None:
        if self._prefetch_state is not None:
            self._consume_prefetched_embeddings(forward_batch)
        else:
            self.ple_embedding.forward_idle(forward_batch)

    def _allocate_prefetch_buffer(
        self, lookup_tokens: int, lookup_ids: torch.Tensor
    ) -> torch.Tensor:
        offloaded_embedding = self.ple_embedding.ngram_embedding
        return offloaded_embedding.allocate_output(
            (lookup_tokens, self.ple_embed_dim), lookup_ids.device
        )

    def _get_prefetch_buffer(
        self, lookup_tokens: int, lookup_ids: torch.Tensor
    ) -> torch.Tensor:
        if get_is_capture_mode():
            buffer = self._graph_prefetch_buffers.get(lookup_tokens)
            if buffer is None:
                buffer = self._allocate_prefetch_buffer(lookup_tokens, lookup_ids)
                self._graph_prefetch_buffers[lookup_tokens] = buffer
            return buffer

        buffer = self._eager_prefetch_buffer
        if buffer is None or buffer.shape[0] < lookup_tokens:
            buffer = self._allocate_prefetch_buffer(lookup_tokens, lookup_ids)
            self._eager_prefetch_buffer = buffer
        return buffer[:lookup_tokens]

    def start_prefetch(
        self,
        batch: Optional[_PLEBatch],
        forward_batch: ForwardBatch,
    ) -> None:
        """Gather PLE rows via UVA while the preceding decoder layer runs."""
        if self._prefetch_stream is None:
            return
        if self._prefetch_state is not None:
            raise RuntimeError("PLE prefetch state was not consumed before reuse")
        if batch is None:
            if not self.ple_embedding.gather_dp_tokens:
                return
            physical_tokens = forward_batch.input_ids.numel()
            ngram_ids = forward_batch.input_ids.new_zeros(
                (physical_tokens, self.ple_embedding.ngram_heads)
            )
        else:
            physical_tokens = batch.physical_tokens
            ngram_ids = self.ple_embedding.compute_ngram_ids(batch)

        lookup_ids, semantic_tokens = self.ple_embedding._prepare_embedding_lookup(
            ngram_ids, forward_batch, physical_tokens
        )
        lookup_tokens = lookup_ids.shape[0]
        if lookup_tokens == 0:
            return
        prefetched = self._get_prefetch_buffer(lookup_tokens, lookup_ids)
        output_view = prefetched.view(lookup_tokens, self.ple_embedding.ngram_heads, -1)
        offloaded_embedding = self.ple_embedding.ngram_embedding

        stream = self._prefetch_stream
        stream.wait_stream(torch.cuda.current_stream())
        lookup_ids.record_stream(stream)
        with torch.cuda.stream(stream):
            offloaded_embedding.gather(lookup_ids, out=output_view)
        self._prefetch_state = prefetched, semantic_tokens, physical_tokens

    def _consume_prefetched_embeddings(
        self, forward_batch: ForwardBatch
    ) -> torch.Tensor:
        if self._prefetch_state is None:
            raise RuntimeError("PLE prefetch state is missing")
        embeddings, semantic_tokens, physical_tokens = self._prefetch_state
        torch.cuda.current_stream().wait_stream(self._prefetch_stream)
        embeddings = self.ple_embedding.ngram_embedding.reduce(embeddings)
        embeddings = embeddings * self.ple_embedding.ngram_embedding.weight_scale
        embeddings = self.ple_embedding._finish_embedding_lookup(
            embeddings,
            semantic_tokens,
            forward_batch,
            physical_tokens,
        )
        self._prefetch_state = None
        return embeddings

    def decode_step(
        self,
        hidden_states: torch.Tensor,
        embeddings: torch.Tensor,
        state_indices: torch.Tensor,
        conv_state: torch.Tensor,
    ) -> torch.Tensor:
        """``forward`` for one decode token a request, every row a real one: over the batch's gathered n-gram rows
        (``ple_embedding``) and its slots of the short-conv state [slots, channels, taps], shifted in place.
        Tensors only, so a static-shape compiler takes it."""
        gated_value, x = self._decode_gate(hidden_states, embeddings)
        # One token a row: the conv's input is the stored window with the token appended, and the next window
        # drops its oldest column.
        index = state_indices.long()
        window = torch.cat(
            [conv_state.index_select(0, index).to(dtype=x.dtype), x.unsqueeze(-1)],
            dim=-1,
        )
        conv_output = self._decode_conv(window)
        conv_state.index_copy_(0, index, window[:, :, 1:].to(dtype=conv_state.dtype))
        return gated_value.flatten(-2) + F.silu(conv_output)

    def verify_step(
        self,
        hidden_states: torch.Tensor,
        embeddings: torch.Tensor,
        state_indices: torch.Tensor,
        conv_state: torch.Tensor,
        checkpoints: torch.Tensor,
        checkpoint_rows: torch.Tensor,
    ) -> torch.Tensor:
        """:meth:`decode_step` for a speculative chain: ``checkpoint_rows`` [B, n] (request-major rows, n tokens a
        request in order), the conv window after each token stored at ``checkpoints[checkpoint_rows[b, t]]``; the
        slot itself is left for the commit after acceptance to set."""
        gated_value, x = self._decode_gate(hidden_states, embeddings)
        requests, steps = checkpoint_rows.shape
        x = x.view(requests, steps, -1)
        index = state_indices.long()
        history = conv_state.index_select(0, index).to(dtype=x.dtype)
        outputs, histories = [], []
        for step in range(steps):
            window = torch.cat([history, x[:, step].unsqueeze(-1)], dim=-1)
            outputs.append(self._decode_conv(window))
            history = window[:, :, 1:]
            histories.append(history)
        # One write (the pool's slot is set by the commit from these).
        checkpoints.index_copy_(
            0, checkpoint_rows.flatten().long(), torch.stack(histories, dim=1).flatten(0, 1).to(checkpoints.dtype)
        )
        conv_output = torch.stack(outputs, dim=1).flatten(0, 1)
        return gated_value.flatten(-2) + F.silu(conv_output)

    def _decode_conv(self, window: torch.Tensor) -> torch.Tensor:
        return F.conv1d(
            window,
            self.conv1d.weight.to(dtype=window.dtype),
            bias=None,
            dilation=self.short_conv_dilation,
            groups=self.conv_channels,
        ).squeeze(-1)

    def _decode_gate(self, hidden_states: torch.Tensor, embeddings: torch.Tensor) -> tuple:
        """The gated value [rows, streams, hidden] and the conv's input [rows, channels] of one token a row."""
        key, _ = self.key_proj(embeddings)
        value, _ = self.value_proj(embeddings)
        rows = hidden_states.shape[0]
        key = key.reshape(rows, self.hc_count, self.hidden_size)
        query = hidden_states.reshape(rows, self.hc_count, self.hidden_size)
        key_normed = self._apply_ple_norm(self.norm_key, key)
        query_normed = self._apply_ple_norm(self.norm_query, query)
        gate = (key_normed * query_normed).sum(dim=-1, keepdim=True)
        gate = gate / math.sqrt(self.hidden_size)
        gate = gate.abs().clamp_min(1e-6).sqrt() * gate.sign()
        gated_value = torch.sigmoid(gate) * value.unsqueeze(-2)
        return gated_value, self._apply_ple_norm(self.norm_conv, gated_value).flatten(-2)

    def forward(
        self,
        hidden_states: torch.Tensor,
        forward_batch: ForwardBatch,
        batch: _PLEBatch,
    ) -> torch.Tensor:
        hidden_states = hidden_states[: batch.processed_tokens]
        if self._prefetch_state is not None:
            embeddings = self._consume_prefetched_embeddings(forward_batch)
        else:
            embeddings = self.ple_embedding(batch, forward_batch)
        key, _ = self.key_proj(embeddings)
        value, _ = self.value_proj(embeddings)
        token_count = hidden_states.shape[0]
        hidden_size = self.hidden_size
        hc_count = self.hc_count
        if hidden_states.shape[-1] != hc_count * hidden_size:
            raise RuntimeError(
                "PLE hidden size does not match its hyper-connection layout: "
                f"expected {hc_count * hidden_size}, got {hidden_states.shape[-1]}"
            )
        key = key.reshape(token_count, hc_count, hidden_size)
        query = hidden_states.reshape(token_count, hc_count, hidden_size)
        key_normed = self._apply_ple_norm(self.norm_key, key)
        query_normed = self._apply_ple_norm(self.norm_query, query)
        from sglang.kernels.ops.elementwise.qwen4_gate import (
            can_fuse_qwen4_gate_reduce,
            fused_qwen4_gate_reduce,
        )

        fused_gate_reduce = (
            self.ple_embedding.enable_ple_fusion
            and batch.mode.is_target_verify()
            and can_fuse_qwen4_gate_reduce(key_normed, query_normed, value)
        )
        if fused_gate_reduce:
            gated_value = fused_qwen4_gate_reduce(key_normed, query_normed, value)
        else:
            gate = (key_normed * query_normed).sum(dim=-1, keepdim=True)
            gate = gate / math.sqrt(hidden_size)
            fused_gate_value = False
            if batch.use_decode_fast_path:
                from sglang.kernels.ops.elementwise.qwen4_gate import (
                    can_fuse_qwen4_gate_value,
                    fused_qwen4_gate_value,
                )

                fused_gate_value = can_fuse_qwen4_gate_value(gate, value)
            if fused_gate_value:
                gated_value = fused_qwen4_gate_value(gate, value)
            else:
                gate = gate.abs().clamp_min(1e-6).sqrt() * gate.sign()
                gate = torch.sigmoid(gate)
                gated_value = gate * value.unsqueeze(-2)
        gated_value_normed = self._apply_ple_norm(self.norm_conv, gated_value)
        gated_value = gated_value.flatten(-2)
        gated_value_normed = gated_value_normed.flatten(-2)
        if self.ple_embedding.enable_ple_fusion and batch.mode.is_target_verify():
            from sglang.kernels.ops.mamba.qwen4_short_conv import (
                can_fuse_qwen4_verify_conv,
                fused_qwen4_verify_conv,
            )

            pool = get_req_to_token_pool()
            conv_args = (
                gated_value_normed,
                gated_value,
                self.conv1d.weight,
                pool.short_conv_layer_cache(self.layer_id),
                batch.state_indices,
                batch.valid_tokens,
                batch.row_width,
                self.short_conv_dilation,
                pool.short_conv_layer_intermediate_cache(self.layer_id),
            )
            if can_fuse_qwen4_verify_conv(*conv_args):
                output = fused_qwen4_verify_conv(*conv_args)
                return _pad_token_rows(output, batch.physical_tokens)
        conv_output = self._short_conv(
            gated_value_normed,
            forward_batch,
            batch,
        )
        output = gated_value + conv_output
        if not batch.use_decode_fast_path:
            output = torch.where(
                batch.valid_tokens.unsqueeze(-1),
                output,
                torch.zeros_like(output),
            )
        return _pad_token_rows(output, batch.physical_tokens)


class Qwen4ExpLayerExtensionMixin:
    def _init_qwen4_exp_layer_extensions(
        self,
        config: Qwen4ExpTextConfig,
        layer_id: int,
        quant_config: Optional[QuantizationConfig] = None,
        prefix: str = "",
    ) -> None:
        self.hc_count = config.hc_count
        self.hidden_size = config.hidden_size
        self.ple = None

        for attr_name in (
            "input_layernorm",
            "post_attention_layernorm",
            "layer_communicator",
        ):
            if hasattr(self, attr_name):
                delattr(self, attr_name)

        if (layer_id + 1) in config.ple_layer_ids:
            ple_layer_ids_sorted = sorted(set(config.ple_layer_ids))
            ple_layer_index = {
                abs_id: index for index, abs_id in enumerate(ple_layer_ids_sorted)
            }[layer_id + 1]
            # Strip the block-type segment like the dense mlp (PLE is attn's sibling);
            # else the quant prefix misses the ckpt skip-list -> NaN.
            ple_prefix = prefix.replace(".linear_attn", "").replace(".self_attn", "")
            self.ple = Qwen4ExpPLELayer(
                config,
                quant_config=quant_config,
                prefix=f"{ple_prefix}.ple" if ple_prefix else "ple",
                layer_id=layer_id,
                ple_layer_index=ple_layer_index,
            )

        hc_config = HyperConnectionConfig(
            hc_count=self.hc_count,
            hidden_size=self.hidden_size,
            params_dtype=torch.bfloat16,
            hc_lowrank=config.hc_lowrank,
            rms_norm_eps=config.rms_norm_eps,
            hc_per_branch_norm=True,
        )
        self.attn_hyper_connection = GatedResidual(
            hc_config,
            use_mix=True,
            use_combine=True,
        )
        self.mlp_hyper_connection = GatedResidual(
            hc_config,
            use_mix=True,
            use_combine=True,
        )

    def _prepare_qwen4_exp_attn(
        self,
        hidden_states: torch.Tensor,
        residual: Optional[torch.Tensor],
        forward_batch: ForwardBatch,
        *,
        ple_batch: Optional[_PLEBatch],
    ):
        hc_dim = self.hc_count * self.hidden_size
        if hidden_states.shape[-1] != hc_dim:
            assert hidden_states.shape[-1] == self.hidden_size
            hidden_states = torch.cat(
                [hidden_states for _ in range(self.hc_count)], dim=-1
            )

        if self.ple is not None:
            if ple_batch is None:
                if not _get_ple_forward_mode(forward_batch).is_idle():
                    raise RuntimeError(
                        "non-idle Qwen4 PLE forward is missing its batch"
                    )
                self.ple.forward_idle(forward_batch)
            else:
                ple_query = (
                    hidden_states if residual is None else hidden_states + residual
                )
                hidden_states = hidden_states + self.ple(
                    ple_query, forward_batch, ple_batch
                )

        hidden_states, residual = self.attn_hyper_connection.mix(hidden_states)
        return hidden_states, residual

    def _prepare_qwen4_exp_mlp(
        self,
        hidden_states: torch.Tensor,
        residual: Optional[torch.Tensor],
        forward_batch: ForwardBatch,
    ):
        if not forward_batch.forward_mode.is_idle():
            hidden_states = attn_tp_all_reduce(hidden_states)
        hidden_states = self.attn_hyper_connection.combine(hidden_states, residual)
        hidden_states, residual = self.mlp_hyper_connection.mix(hidden_states)
        return hidden_states, residual

    def _hpu_decode_hyper_input(
        self,
        hidden_states: torch.Tensor,
        forward_batch: ForwardBatch,
        ple_batch: Optional[_PLEBatch],
        ple_rows: Optional[torch.Tensor],
        verify: Optional["_HPUVerifyState"] = None,
    ) -> torch.Tensor:
        """A Gaudi decode step's hyper-connection streams; ``ple_rows`` are the n-gram layer's gathered rows when
        the caller made the host's part of the step (``Qwen4ExpModel._replay_decode``)."""
        if self.ple is None:
            if hidden_states.shape[-1] == self.hc_count * self.hidden_size:
                return hidden_states
            return self.hpu_hyper_input(hidden_states, None)
        if ple_rows is None:
            if ple_batch is None or ple_batch.processed_tokens != hidden_states.shape[0]:
                raise RuntimeError("a Qwen4 PLE decode step takes its batch, one real token a row")
            ple_rows = self.ple.ple_embedding(ple_batch, forward_batch)
        elif ple_rows.shape[0] != hidden_states.shape[0]:
            raise RuntimeError("a Qwen4 PLE decode step takes one row of n-gram embeddings a token")
        pool = get_req_to_token_pool()
        if verify is not None:
            return self.hpu_verify_hyper_input(
                hidden_states,
                ple_rows,
                forward_batch.req_pool_indices,
                pool.req_index_to_mamba_index_mapping,
                pool.short_conv_layer_cache(self.ple.layer_id),
                *verify.ple_checkpoints(self.ple.layer_id),
            )
        return self.hpu_hyper_input(
            hidden_states,
            ple_rows,
            forward_batch.req_pool_indices,
            forward_batch.out_cache_loc,
            pool.req_index_to_mamba_index_mapping,
            pool.short_conv_layer_cache(self.ple.layer_id),
        )

    def hpu_verify_hyper_input(
        self,
        hidden_states: torch.Tensor,
        ple_rows: torch.Tensor,
        req_pool_indices: torch.Tensor,
        mamba_index_mapping: torch.Tensor,
        ple_conv_state: torch.Tensor,
        checkpoints: torch.Tensor,
        checkpoint_rows: torch.Tensor,
    ) -> torch.Tensor:
        """:meth:`hpu_hyper_input` for the n-gram layer of a speculative chain (``Qwen4ExpPLELayer.verify_step``);
        tensors only."""
        if hidden_states.shape[-1] != self.hc_count * self.hidden_size:
            hidden_states = torch.cat([hidden_states for _ in range(self.hc_count)], dim=-1)
        state_indices = _ple_decode_state_indices(req_pool_indices, None, mamba_index_mapping)
        return hidden_states + self.ple.verify_step(
            hidden_states, ple_rows, state_indices, ple_conv_state, checkpoints, checkpoint_rows
        )

    def hpu_hyper_input(
        self,
        hidden_states: torch.Tensor,
        ple_rows: Optional[torch.Tensor],
        req_pool_indices: Optional[torch.Tensor] = None,
        out_cache_loc: Optional[torch.Tensor] = None,
        mamba_index_mapping: Optional[torch.Tensor] = None,
        ple_conv_state: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """The embedding widened to the streams (first layer) plus the n-gram layer's, for one decode token a
        request; tensors only, so Gaudi compiles it."""
        if hidden_states.shape[-1] != self.hc_count * self.hidden_size:
            hidden_states = torch.cat([hidden_states for _ in range(self.hc_count)], dim=-1)
        if self.ple is not None:
            state_indices = _ple_decode_state_indices(req_pool_indices, out_cache_loc, mamba_index_mapping)
            hidden_states = hidden_states + self.ple.decode_step(
                hidden_states, ple_rows, state_indices, ple_conv_state
            )
        return hidden_states

    def _hpu_widen(self, hidden_states: torch.Tensor) -> torch.Tensor:
        """The first layer's input, the embedding, widened to the streams; the streams themselves unchanged."""
        if hidden_states.shape[-1] == self.hc_count * self.hidden_size:
            return hidden_states
        return torch.cat([hidden_states for _ in range(self.hc_count)], dim=-1)

    def _hpu_prefill_hyper_input(self, hidden_states, forward_batch, ple_batch, rows) -> torch.Tensor:
        """A Gaudi prefill layer's streams, ``rows.rows`` of them (``prefill_buckets``): the n-gram layer's addition
        reads across each sequence (its short conv), so it runs on the real rows; widening the embedding to the
        streams is left to the compiled part (``_hpu_widen``)."""
        if self.ple is None:
            return hidden_states
        from sglang.srt.hardware_backend.hpu.prefill_buckets import pad_rows

        real = self._hpu_widen(hidden_states[: rows.tokens])
        if ple_batch is None:
            raise RuntimeError("a Qwen4 PLE prefill forward is missing its batch")
        return pad_rows(real + self.ple(real, forward_batch, ple_batch), rows.rows)

    def _hpu_mlp_block(self, block_output: torch.Tensor, attn_residual: tuple) -> torch.Tensor:
        """From the mixer's output to the layer's: the attention combine (over the attention mix's residual), the MLP
        mix, the MoE block and the MLP combine."""
        hidden_states, residual = self.attn_hyper_connection.combine_mix(
            block_output, attn_residual, self.mlp_hyper_connection
        )
        hidden_states = self.mlp(hidden_states)
        return self.mlp_hyper_connection.combine(hidden_states, residual)

    def _qwen4_exp_use_dp_moe_gather(self) -> bool:
        return get_parallel().attn_dp_size > 1 and get_moe_a2a_backend().is_none()

    def _qwen4_exp_use_attn_tp_a2a_scatter(self) -> bool:
        return get_parallel().attn_tp_size > 1 and not get_moe_a2a_backend().is_none()

    def _run_qwen4_exp_mlp(
        self,
        hidden_states: torch.Tensor,
        forward_batch: ForwardBatch,
    ) -> torch.Tensor:
        if not self.config.num_experts:
            return self.mlp(hidden_states)

        use_dp_moe_gather = self._qwen4_exp_use_dp_moe_gather()
        use_attn_tp_a2a_scatter = self._qwen4_exp_use_attn_tp_a2a_scatter()

        if use_dp_moe_gather:
            hidden_states, local_hidden_states = (
                get_global_dp_buffer(get_parallel().tp_group),
                hidden_states,
            )
            dp_gather_replicate(hidden_states, local_hidden_states, forward_batch)
        elif hidden_states.shape[0] == 0 and get_moe_a2a_backend().is_none():
            # Only safe to short-circuit an empty batch when the MoE holds no collective;
            # under deepep an idle DP rank must still join dispatch/combine or peers hang.
            return hidden_states

        attn_tp_chunks = None
        if use_attn_tp_a2a_scatter:
            attn_tp_size = get_parallel().attn_tp_size
            attn_tp_chunks = list(hidden_states.tensor_split(attn_tp_size))
            hidden_states = attn_tp_chunks[get_parallel().attn_tp_rank].contiguous()

        hidden_states = self.mlp(hidden_states, forward_batch)

        if use_dp_moe_gather:
            hidden_states, global_hidden_states = (
                get_local_dp_buffer(get_parallel().tp_group),
                hidden_states,
            )
            if should_use_dp_reduce_scatterv():
                get_parallel().tp_group.reduce_scatterv(
                    global_hidden_states,
                    output=hidden_states,
                    sizes=get_dp_global_num_tokens(),
                )
            else:
                dp_scatter(hidden_states, global_hidden_states, forward_batch)
        elif use_attn_tp_a2a_scatter:
            assert attn_tp_chunks is not None
            gathered = [torch.empty_like(t) for t in attn_tp_chunks]
            attn_tp_all_gather(gathered, hidden_states.contiguous())
            hidden_states = torch.cat(gathered)

        return hidden_states

    def _postprocess_qwen4_exp_layer(
        self,
        hidden_states: torch.Tensor,
        residual: Optional[torch.Tensor],
        forward_batch: ForwardBatch,
    ):
        hidden_states = self.mlp_hyper_connection.combine(hidden_states, residual)
        return hidden_states, None


class Qwen4ExpLinearDecoderLayer(
    Qwen4ExpLayerExtensionMixin, Qwen3_5LinearDecoderLayer
):
    def __init__(
        self,
        config: Qwen4ExpTextConfig,
        layer_id: int,
        quant_config: Optional[QuantizationConfig] = None,
        prefix: str = "",
        alt_stream: Optional[torch.cuda.Stream] = None,
        is_nextn: bool = False,
    ) -> None:
        super().__init__(config, layer_id, quant_config, prefix, alt_stream, is_nextn)
        self._init_qwen4_exp_layer_extensions(config, layer_id, quant_config, prefix)
        self._hpu_state_offset = None

    def forward(
        self,
        hidden_states: torch.Tensor,
        residual: Optional[torch.Tensor],
        **kwargs,
    ):
        forward_batch = kwargs.get("forward_batch", None)
        if _is_hpu and (forward_batch.forward_mode.is_decode() or kwargs.get("qsa_plan") is not None):
            return self._forward_hpu_decode(
                hidden_states,
                residual,
                forward_batch,
                kwargs.get("ple_batch"),
                kwargs.get("ple_rows"),
                kwargs.get("hpu_verify"),
            )
        if kwargs.get("hpu_prefill") is not None:
            return self._forward_hpu_prefill(hidden_states, forward_batch, kwargs.get("ple_batch"), kwargs["hpu_prefill"])

        hidden_states, residual = self._prepare_qwen4_exp_attn(
            hidden_states,
            residual,
            forward_batch,
            ple_batch=kwargs.get("ple_batch"),
        )

        if not forward_batch.forward_mode.is_idle():
            hidden_states = self.linear_attn(hidden_states, forward_batch)

        hidden_states, residual = self._prepare_qwen4_exp_mlp(
            hidden_states, residual, forward_batch
        )
        hidden_states = self._run_qwen4_exp_mlp(hidden_states, forward_batch)
        return self._postprocess_qwen4_exp_layer(hidden_states, residual, forward_batch)


    def _forward_hpu_prefill(self, hidden_states, forward_batch, ple_batch, rows):
        """A Gaudi prefill forward of the layer on ``rows.rows`` rows (the real ones then zero rows,
        ``prefill_buckets``): the compiled token-wise parts around the GDN core, which takes the real rows."""
        from sglang.srt.hardware_backend.hpu.prefill_buckets import pad_rows

        def run_torch():
            hyper_input = self._hpu_prefill_hyper_input(hidden_states, forward_batch, ple_batch, rows)
            mixed_qkv, z, b, a, attn_residual = self.hpu_prefill_project(hyper_input)
            tokens = rows.tokens
            core = self.linear_attn.attn(forward_batch, mixed_qkv=mixed_qkv[:tokens], a=a[:tokens], b=b[:tokens])
            core = pad_rows(core.reshape(tokens, *z.shape[1:]), rows.rows)
            return self.hpu_prefill_output(core, z, attn_residual), None

        if self.ple is None and os.environ.get("SGLANG_HPU_QWEN4_AOT_CHECK") == "1":
            from sglang.srt.hardware_backend.hpu.aot_qwen4 import check_gdn_layer

            gdn_index = get_req_to_token_pool().mamba2_layer_index(self.linear_attn.attn.layer_id)
            return check_gdn_layer(self, gdn_index, hidden_states, forward_batch, rows, run_torch)
        return run_torch()

    def hpu_prefill_project(self, hyper_input: torch.Tensor):
        """A prefill's streams to the GDN core's inputs (mixed q/k/v, z, b, a) and the attention mix's residual;
        tensors only, so Gaudi compiles it (one graph a bucket of rows)."""
        hidden_states, attn_residual = self.attn_hyper_connection.mix(self._hpu_widen(hyper_input))
        mixed_qkv, z, b, a = self.linear_attn.hpu_project(hidden_states)
        return mixed_qkv, z, b, a, attn_residual

    def hpu_prefill_output(self, core: torch.Tensor, z: torch.Tensor, attn_residual: tuple) -> torch.Tensor:
        """From the GDN core's output to the layer's: the gated norm, the output projection and the rest of the layer
        (``_hpu_mlp_block``); tensors only, so Gaudi compiles it."""
        return self._hpu_mlp_block(self.linear_attn.hpu_output(core, z), attn_residual)

    def _forward_hpu_decode(self, hidden_states, residual, forward_batch, ple_batch, ple_rows, verify=None):
        """A Gaudi decode step: one compiled graph (``Qwen4ExpModel._compile_decode_parts_for_hpu``) over the GDN
        backend's slot indices and the state pool; a speculative chain (``verify``) steps each request's tokens in
        order and keeps the state after each for the commit."""
        if residual is not None:
            raise RuntimeError("a Qwen4 layer's streams arrive whole, without a residual")
        hyper_input = self._hpu_decode_hyper_input(hidden_states, forward_batch, ple_batch, ple_rows, verify)
        backend = get_attn_backend().linear_attn_backend
        pool = backend.req_to_token_pool
        layer_id = self.linear_attn.attn.layer_id
        if verify is not None:
            hidden_states = self.hpu_verify_step(
                hyper_input,
                pool.mamba2_layer_cache(layer_id).conv[0],
                pool.mamba_pool.mamba_cache.temporal,
                backend.forward_metadata.mamba_cache_indices,
                self.hpu_state_offset(),
                *verify.gdn_checkpoints(pool.mamba2_layer_index(layer_id)),
            )
            return hidden_states, None
        hidden_states = self.hpu_decode_step(
            hyper_input,
            self.hpu_conv_rows(),
            pool.mamba_pool.mamba_cache.temporal,
            backend.forward_metadata.mamba_cache_indices,
            self.hpu_state_offset(),
        )
        return hidden_states, None

    def hpu_verify_step(
        self,
        hyper_input: torch.Tensor,
        conv_states: torch.Tensor,
        ssm_pool: torch.Tensor,
        cache_indices: torch.Tensor,
        state_offset: torch.Tensor,
        ssm_checkpoints: torch.Tensor,
        conv_checkpoints: torch.Tensor,
        checkpoint_rows: torch.Tensor,
    ) -> torch.Tensor:
        """:meth:`hpu_decode_step` for a speculative chain, rows request-major: the projections and the rest of the
        layer over every row, the GDN step token by token, each step's recurrent state and conv window stored at
        ``checkpoint_rows[b, t]`` of the verify buffers (the commit after acceptance takes the accepted step's)."""
        from sglang.srt.layers.attention.linear.kernels import gdn_hpu

        hidden_states, attn_residual = self.attn_hyper_connection.mix(hyper_input)
        mixed_qkv, z, b, a = self.linear_attn.hpu_project(hidden_states)
        attn = self.linear_attn.attn
        requests, steps = checkpoint_rows.shape
        index = cache_indices.long()
        # The chain is carried in the graph: nothing here writes the pools (the commit does, from the checkpoints),
        # and each checkpoint buffer is written once.
        outputs, states, windows = gdn_hpu.verify_chain(
            mixed_qkv.view(requests, steps, -1),
            a.view(requests, steps, -1),
            b.view(requests, steps, -1),
            window=conv_states.index_select(0, index),
            state=ssm_pool.flatten(0, 1).index_select(0, index + state_offset),
            conv_weights=attn.conv_weights,
            conv_bias=attn.bias,
            activation=attn.activation,
            A_log=attn.A_log,
            dt_bias=attn.dt_bias,
        )
        rows = checkpoint_rows.flatten().long()
        ssm_checkpoints.index_copy_(0, rows, states.flatten(0, 1).to(ssm_checkpoints.dtype))
        conv_checkpoints.index_copy_(0, rows, windows.flatten(0, 1).to(conv_checkpoints.dtype))
        core_attn_out = outputs.flatten(0, 1).unsqueeze(0)
        block_output = self.linear_attn.hpu_output(core_attn_out, z)
        return self._hpu_mlp_block(block_output, attn_residual)

    def hpu_state_offset(self) -> torch.Tensor:
        """This layer's first row of the stacked recurrent-state pool, on the card: a tensor, not a graph constant,
        so the layers share one graph. Made at the first call, a host copy a replayed step cannot contain
        (``Qwen4ExpModel._replay_decode`` calls it before the step)."""
        if self._hpu_state_offset is None:
            pool = get_attn_backend().linear_attn_backend.req_to_token_pool
            ssm_pool = pool.mamba_pool.mamba_cache.temporal
            self._hpu_state_offset = torch.tensor(
                pool.mamba2_layer_index(self.linear_attn.attn.layer_id) * ssm_pool.shape[1],
                dtype=torch.int32,
                device=ssm_pool.device,
            )
        return self._hpu_state_offset

    def hpu_decode_step(
        self,
        hyper_input: torch.Tensor,
        conv_states: torch.Tensor,
        ssm_pool: torch.Tensor,
        cache_indices: torch.Tensor,
        state_offset: torch.Tensor,
    ) -> torch.Tensor:
        """The whole layer for one decode token a request: mix, the GDN projection, its step on the conv and
        recurrent state (in place, ``gdn_hpu.decode_step``), the gated output, and the rest of the layer; tensors
        only, so Gaudi compiles it."""
        from sglang.srt.hardware_backend.hpu import gdn_native

        hidden_states, attn_residual = self.attn_hyper_connection.mix(hyper_input)
        linear = self.linear_attn
        qkvz, ba = linear._forward_input_proj(hidden_states)
        # Rows (layer * slots + slot) of the stacked pools: the conv pool's (``hpu_conv_rows``) and the state pool's.
        indices = (cache_indices + state_offset).to(torch.int32)
        mixed_qkv, decay, beta = gdn_native.conv_gate(
            qkvz, conv_states, self._hpu_conv_taps, indices, ba, self._hpu_neg_exp_a, self._hpu_dt_bias
        )
        core = gdn_native.decode_in_place(mixed_qkv, decay, beta, ssm_pool=ssm_pool, indices=indices)
        norm = linear.norm
        normed = gdn_native.gated_norm(
            core.reshape(core.shape[0], -1),
            qkvz,
            norm.weight,
            norm.eps,
            mixed_qkv.shape[1],
            norm.activation in ("swish", "silu"),
        )
        block_output, _ = linear.out_proj(normed)
        return self._hpu_mlp_block(block_output, attn_residual)

    def bind_hpu_gdn(self) -> None:
        """Constants of the fused decode kernels (``gdn_native.conv_gate`` / ``gated_norm``), made once after the
        weights are loaded (``precompile_kernels_after_loading``): the conv taps taps-major, ``-exp(A_log)`` and
        ``dt_bias`` in FP32."""
        from sglang.srt.hardware_backend.hpu import gdn_native

        gdn_native.load()
        attn = self.linear_attn.attn
        norm = self.linear_attn.norm
        if attn.bias is not None or attn.activation not in ("silu", "swish"):
            raise NotImplementedError("the fused Gaudi GDN decode takes a SiLU conv without bias")
        if (
            norm.group_size is not None
            or not norm.norm_before_gate
            or norm.bias is not None
            or norm.activation not in ("sigmoid", "swish", "silu")
            or norm.weight.shape != (128,)
            or norm.weight.dtype != torch.bfloat16
        ):
            raise NotImplementedError("the fused Gaudi GDN decode norm is a per-128-head gated RMS norm, BF16 weight")
        self._hpu_conv_taps = attn.conv_weights.t().contiguous()
        self._hpu_neg_exp_a = -torch.exp(attn.A_log.detach().float()).contiguous()
        self._hpu_dt_bias = attn.dt_bias.detach().float().contiguous()

    def hpu_conv_rows(self) -> torch.Tensor:
        """Every layer's conv windows, the [layers, slots, 3, W] pool itself (a view would reach the kernel as a copy
        and its in-place window writes would be lost); its rows (layer * slots + slot) are the recurrent-state rows
        (``hpu_state_offset`` + slot), and every layer passes the same tensor."""
        pool = get_attn_backend().linear_attn_backend.req_to_token_pool
        conv = pool.mamba_pool.mamba_cache.conv[0]
        temporal = pool.mamba_pool.mamba_cache.temporal
        if conv.dim() != 4 or conv._base is not None or not conv.is_contiguous() or conv.shape[:2] != temporal.shape[:2]:
            raise NotImplementedError(
                f"the fused Gaudi GDN decode needs the conv pool as a contiguous [layers, slots, 3, W] base tensor with "
                f"the state pool's layers and slots, got {tuple(conv.shape)} (view {conv._base is not None}, "
                f"contiguous {conv.is_contiguous()}) and {tuple(temporal.shape)}"
            )
        return conv


class Qwen4ExpAttentionDecoderLayer(
    Qwen4ExpLayerExtensionMixin, Qwen3_5AttentionDecoderLayer
):
    def __init__(
        self,
        config: Qwen4ExpTextConfig,
        layer_id: int,
        quant_config: Optional[QuantizationConfig] = None,
        prefix: str = "",
        alt_stream: Optional[torch.cuda.Stream] = None,
        is_nextn: bool = False,
    ) -> None:
        config.attn_output_gate = True
        super().__init__(config, layer_id, quant_config, prefix, alt_stream, is_nextn)
        from sglang.srt.layers.attention.qsa.config import is_qwen_qsa
        from sglang.srt.layers.attention.qsa.glue import build_qsa_indexer

        self.is_qsa = is_qwen_qsa(config)
        if self.is_qsa:
            self.indexer = build_qsa_indexer(
                config=config,
                layer_id=layer_id,
                quant_config=quant_config,
                prefix=f"{prefix}.indexer" if prefix else "indexer",
                rotary_emb=self.rotary_emb,
            )
        self._init_qwen4_exp_layer_extensions(config, layer_id, quant_config, prefix)

    def _compute_qsa_topk_indices(
        self,
        hidden_states: torch.Tensor,
        positions: torch.Tensor,
        forward_batch: ForwardBatch,
    ) -> torch.Tensor:
        from sglang.srt.layers.attention.qsa.glue import (
            get_qsa_indexer_metadata,
            resolve_qsa_sparse_backend,
        )

        backend = get_attn_backend()
        sparse_backend = resolve_qsa_sparse_backend(backend)
        should_reuse = getattr(sparse_backend, "should_reuse_mtp_sparse_indices", None)
        if should_reuse is not None and should_reuse(forward_batch):
            # MTP decode steps reuse the draft-extend's target-aligned
            # selection; the indexer never runs inside the decode graph.
            return sparse_backend.lookup_mtp_sparse_indices(
                forward_batch, self.layer_id
            )
        indexer_metadata = get_qsa_indexer_metadata(
            backend, self.layer_id, forward_batch
        )
        topk_indices = self.indexer(
            hidden_states,
            positions,
            forward_batch,
            indexer_metadata,
        )
        should_capture = getattr(
            sparse_backend, "should_capture_mtp_sparse_indices", None
        )
        if should_capture is not None and should_capture(forward_batch):
            sparse_backend.capture_mtp_sparse_indices(
                topk_indices, forward_batch, self.layer_id, metadata=indexer_metadata
            )
        return topk_indices

    def self_attention(
        self,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
        forward_batch: ForwardBatch,
    ) -> torch.Tensor:
        overlap_indexer = (
            self.is_qsa
            and self.alt_stream is not None
            and get_is_capture_mode()
            and hidden_states.shape[0] < _QSA_INDEXER_OVERLAP_TOKEN_THRESHOLD
        )
        attention_kwargs = {}
        if overlap_indexer:
            # Safe to overlap: the indexer reads only hidden_states/positions,
            # and writes QSA-private pool buffers.
            current_stream = torch.cuda.current_stream()
            self.alt_stream.wait_stream(current_stream)

        q, k, v, gate = self._prepare_qkv_gate(
            positions=positions,
            hidden_states=hidden_states,
            forward_batch=forward_batch,
        )

        if overlap_indexer:
            with torch.cuda.stream(self.alt_stream):
                topk_indices = self._compute_qsa_topk_indices(
                    hidden_states, positions, forward_batch
                )
            current_stream.wait_stream(self.alt_stream)
            # Allocated on alt_stream, consumed by attention on the current
            # stream; tell the caching allocator before alt_stream is reused.
            topk_indices.record_stream(current_stream)
            attention_kwargs["topk_indices"] = topk_indices
        elif self.is_qsa:
            attention_kwargs["topk_indices"] = self._compute_qsa_topk_indices(
                hidden_states, positions, forward_batch
            )

        attn_output = self.attn(q, k, v, forward_batch, **attention_kwargs)
        if gate is not None:
            if attn_output.is_cuda:
                # The strided 3D gate view feeds the kernel directly, so the
                # gate reshape copy disappears along with the sigmoid + mul.
                attn_output = fused_sigmoid_mul(attn_output, gate, inplace=True)
            else:
                gate = gate.reshape(gate.shape[0], -1) if gate.ndim == 3 else gate
                attn_output = attn_output * torch.sigmoid(gate)
        output, _ = self.o_proj(attn_output)
        return output

    def forward(
        self,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
        residual: Optional[torch.Tensor],
        forward_batch: ForwardBatch,
        **kwargs: Any,
    ):
        if kwargs.get("hpu_prefill") is not None:
            return self._forward_hpu_prefill(
                positions, hidden_states, forward_batch, kwargs.get("ple_batch"), kwargs["hpu_prefill"]
            )
        if _is_hpu and (forward_batch.forward_mode.is_decode() or kwargs.get("qsa_plan") is not None):
            # A speculative chain's rows are decode rows here (each its own length, from the step's plan).
            return self._forward_hpu_decode(
                positions,
                hidden_states,
                residual,
                forward_batch,
                kwargs.get("ple_batch"),
                kwargs.get("ple_rows"),
                kwargs.get("qsa_plan"),
                kwargs.get("hpu_verify"),
            )

        hidden_states, residual = self._prepare_qwen4_exp_attn(
            hidden_states,
            residual,
            forward_batch,
            ple_batch=kwargs.get("ple_batch"),
        )

        if not forward_batch.forward_mode.is_idle():
            hidden_states = self.self_attention(
                positions=positions,
                hidden_states=hidden_states,
                forward_batch=forward_batch,
            )

        hidden_states, residual = self._prepare_qwen4_exp_mlp(
            hidden_states, residual, forward_batch
        )
        hidden_states = self._run_qwen4_exp_mlp(hidden_states, forward_batch)
        return self._postprocess_qwen4_exp_layer(hidden_states, residual, forward_batch)


    def _forward_hpu_prefill(self, positions, hidden_states, forward_batch, ple_batch, rows):
        """A Gaudi prefill forward of the layer on ``rows.rows`` rows (``prefill_buckets``): the compiled token-wise
        parts around the indexer's state writes and the sparse attention, which take the real rows. The attention
        selects each request's tokens itself (``HPUQwenSparseAttnBackend._attend_prefill``), from the indexer's
        queries: none when every row selects every earlier token (``selects_all``)."""
        from sglang.srt.hardware_backend.hpu.attention.qsa_backend import PrefillSelection
        from sglang.srt.hardware_backend.hpu.prefill_buckets import pad_rows
        from sglang.srt.layers.attention.qsa.glue import get_qsa_indexer_metadata, resolve_qsa_sparse_backend

        hyper_input = self._hpu_prefill_hyper_input(hidden_states, forward_batch, ple_batch, rows)
        if os.environ.get("SGLANG_HPU_QWEN4_AOT_CHECK") == "1" and not getattr(self, "_aot_checking", False):
            from sglang.srt.hardware_backend.hpu.aot_qwen4 import check_qsa_layer

            def run_torch():
                self._aot_checking = True
                try:
                    return self._forward_hpu_prefill(positions, hidden_states, forward_batch, ple_batch, rows)
                finally:
                    self._aot_checking = False

            return check_qsa_layer(self, hyper_input, positions, forward_batch, rows, run_torch)
        q, k, v, gate, index_q, token_k, attn_residual = self.hpu_prefill_project(rows.positions, hyper_input)
        tokens = rows.tokens
        backend = get_attn_backend()
        sparse = resolve_qsa_sparse_backend(backend)
        self.indexer.hpu_prefill_update(
            token_k, positions, get_qsa_indexer_metadata(backend, self.layer_id, forward_batch), rows
        )
        selection = None
        if not sparse.selects_all(forward_batch):
            selection = PrefillSelection(
                index_q=index_q,
                compressed_keys=sparse.token_to_kv_pool.get_qsa_compressed_k_buffer(self.layer_id),
                block_topk=self.indexer.block_topk,
            )
        attn_output = self.attn(q[:tokens], k[:tokens], v[:tokens], forward_batch, topk_indices=selection)
        attn_output = pad_rows(attn_output.reshape(tokens, -1), rows.rows)
        return self.hpu_prefill_output(attn_output, gate, attn_residual), None

    def hpu_prefill_project(self, positions: torch.Tensor, hyper_input: torch.Tensor):
        """A prefill's streams to q/k/v with RoPE, the output gate, the indexer's queries and token keys, and the
        attention mix's residual; tensors only, so Gaudi compiles it (one graph a bucket of rows)."""
        hidden_states, attn_residual = self.attn_hyper_connection.mix(self._hpu_widen(hyper_input))
        q, k, v, gate = self.forward_prepare_native(positions, hidden_states)
        index_q, token_k = self.indexer.hpu_prefill_project(hidden_states, positions)
        return q, k, v, gate, index_q, token_k, attn_residual

    def hpu_prefill_output(self, attn_output: torch.Tensor, gate: torch.Tensor, attn_residual: tuple) -> torch.Tensor:
        """From the attention's output to the layer's: the output gate and projection and the rest of the layer;
        tensors only, so Gaudi compiles it."""
        return self._hpu_mlp_block(self.hpu_attention_output(attn_output, gate), attn_residual)

    def _forward_hpu_decode(
        self, positions, hidden_states, residual, forward_batch, ple_batch, ple_rows, qsa_plan, verify=None
    ):
        """A Gaudi decode step: one compiled graph (``Qwen4ExpModel._compile_decode_parts_for_hpu``) over the
        sparse-attention backend's plan and the KV pool's buffers."""
        from sglang.srt.layers.attention.qsa.glue import resolve_qsa_sparse_backend

        if not self.is_qsa:
            raise NotImplementedError("Qwen4 attention layers on Gaudi are sparse (QSA)")
        backend = resolve_qsa_sparse_backend(get_attn_backend())
        pool = backend.token_to_kv_pool
        if residual is not None:
            raise RuntimeError("a Qwen4 layer's streams arrive whole, without a residual")
        hyper_input = self._hpu_decode_hyper_input(hidden_states, forward_batch, ple_batch, ple_rows, verify)
        hidden_states = self.hpu_decode_step(
            positions,
            hyper_input,
            forward_batch.out_cache_loc,
            # The step's caller plans once for every layer; without one, this layer plans.
            (
                qsa_plan
                if qsa_plan is not None
                else backend.plan_decode(
                    forward_batch.seq_lens,
                    forward_batch.req_pool_indices,
                    backend.decode_width(int(forward_batch.seq_lens_cpu.max())),
                )
            ),
            pool.get_qsa_key_state_buffer(self.layer_id),
            pool.qsa_rope_position_buffer,
            pool.get_qsa_compressed_k_buffer(self.layer_id),
            pool.get_key_buffer(self.layer_id),
            pool.get_value_buffer(self.layer_id),
            pool.qsa_compressed_page_size,
        )
        return hidden_states, None

    def hpu_decode_step(
        self,
        positions: torch.Tensor,
        hyper_input: torch.Tensor,
        out_cache_loc: torch.Tensor,
        plan: tuple,
        key_state: torch.Tensor,
        rope_ring: torch.Tensor,
        compressed_keys: torch.Tensor,
        k_cache: torch.Tensor,
        v_cache: torch.Tensor,
        compressed_page_size: int,
    ) -> torch.Tensor:
        """The whole layer for one decode token a request: mix, q/k/v, the indexer's selection (its ring and
        compressed keys written in place), the K/V write, sparse attention, and the rest of the layer; tensors
        only, so Gaudi compiles it. ``plan`` is the backend's ``plan_decode`` (``hpu.attention.qsa_backend.DecodePlan``)."""
        from sglang.srt.hardware_backend.hpu.attention import qsa_backend

        (
            logical_positions, sequence_lengths, ring_slots, write_locs, group_ring_locs, page_table,
            compressed_lengths, token_slot_table,
        ) = plan
        hidden_states, attn_residual = self.attn_hyper_connection.mix(hyper_input)
        q, k, v, gate = self.forward_prepare_native(positions, hidden_states)
        slots = self.indexer.decode_step(
            hidden_states,
            positions,
            logical_positions=logical_positions,
            sequence_lengths=sequence_lengths,
            ring_slots=ring_slots,
            write_locs=write_locs,
            group_ring_locs=group_ring_locs,
            page_table=page_table,
            compressed_lengths=compressed_lengths,
            key_state=key_state,
            rope_ring=rope_ring,
            compressed_keys=compressed_keys,
            compressed_page_size=compressed_page_size,
            token_slot_table=token_slot_table,
        )
        attn_output = qsa_backend.decode_attend(
            q, k, v, k_cache, v_cache, out_cache_loc, slots,
            heads=self.attn.tp_q_head_num,
            kv_heads=self.attn.tp_k_head_num,
            scaling=self.attn.scaling,
            **qsa_backend._kv_scales(self.attn),
        )
        block_output = self.hpu_attention_output(attn_output, gate)
        return self._hpu_mlp_block(block_output, attn_residual)


def _track_decode_states(forward_batch: ForwardBatch) -> None:
    """The prefix cache's decode snapshot (extra_buffer): a row whose length lands on the track grid this step donates
    its state. The replayed step wrote the working slots, so the whole slot - GDN conv and recurrent state, the n-gram
    layer's conv window, and its history (committed before this) - is copied to the row's track slot, after the step
    on the same queue. Rows off the grid copy nothing."""
    if forward_batch.mamba_track_mask is None:
        return
    if forward_batch.mamba_track_mask_cpu is None:
        raise RuntimeError("a tracked Gaudi decode step needs mamba_track_mask_cpu")
    rows = [row for row, tracked in enumerate(forward_batch.mamba_track_mask_cpu) if tracked]
    if not rows:
        return
    index = torch.tensor(rows, dtype=torch.long, device=forward_batch.seq_lens.device)
    working = get_attn_backend().linear_attn_backend.forward_metadata.mamba_cache_indices
    get_req_to_token_pool().mamba_pool.copy_from(
        working.index_select(0, index), forward_batch.mamba_track_indices.index_select(0, index)
    )


class _HPUVerifyState:
    """The Gaudi Qwen4 verify program's per-step state: the GDN recurrent state and conv window after each token of
    each request's chain, in buffers of its own (rows ``(layer * requests + b) * width + t``), and its commit of the
    accepted step into the pool slots (``hpu.spec_state`` calls it instead of the pool's intermediate buffers). The
    n-gram layer's conv windows go to the pool's own per-step buffer, which the backend's commit rolls back."""

    def __init__(self):
        from sglang.srt.hardware_backend.hpu import spec_state

        pool = self.pool = get_req_to_token_pool()
        mamba = pool.mamba_pool.mamba_cache
        self.temporal = mamba.temporal  # [layers, slots, HV, V, K]
        self.conv_pool = mamba.conv[0]  # [layers, slots, W - 1, dim]
        if len(mamba.conv) != 1:
            raise NotImplementedError("the Gaudi Qwen4 verify keeps one GDN conv state a layer")
        self.layers = self.temporal.shape[0]
        self.requests = int(pool.size) + 1
        self.width = int(get_spec().speculative_num_draft_tokens)
        rows = self.layers * self.requests * self.width
        self.ssm = torch.empty((rows, *self.temporal.shape[2:]), dtype=self.temporal.dtype, device=self.temporal.device)
        self.conv = torch.empty(
            (rows, *self.conv_pool.shape[2:]), dtype=self.conv_pool.dtype, device=self.conv_pool.device
        )
        self.ple_pool = pool.short_conv_pool
        self._rows = {}
        self.shape = None
        spec_state.program_commit = self.commit_after_verify

    def begin(self, requests: int, width: int) -> None:
        """Before a verify step of ``requests`` chains of ``width`` tokens: its checkpoint rows, made once a shape on
        the card (the step itself may not copy from the host)."""
        if requests > self.requests or width > self.width:
            raise ValueError(f"a verify of {requests} x {width} exceeds its buffers ({self.requests} x {self.width})")
        self.shape = (requests, width)
        if self.shape not in self._rows:
            steps = torch.arange(requests * width, dtype=torch.int32).view(requests, width)
            gdn = [steps + layer * self.requests * width for layer in range(self.layers)]
            ple = self.ple_pool.intermediate_conv_state
            if ple is None:
                raise RuntimeError("the n-gram layer's verify buffer is not allocated")
            if ple.shape[2] != width:
                raise ValueError(f"the n-gram verify buffer holds {ple.shape[2]} steps, not {width}")
            # The pool's n-gram buffer is [layers, requests, width, ...]: its rows by the pool's request stride.
            ple_rows = [steps + layer * ple.shape[1] * width for layer in range(ple.shape[0])]
            self._rows[self.shape] = (
                [rows.to(self.temporal.device) for rows in gdn],
                [rows.to(self.temporal.device) for rows in ple_rows],
            )

    def gdn_checkpoints(self, layer_index: int) -> tuple:
        return self.ssm, self.conv, self._rows[self.shape][0][layer_index]

    def ple_checkpoints(self, layer_id: int) -> tuple:
        buffer = self.ple_pool.intermediate_conv_state
        return buffer.view(-1, *buffer.shape[3:]), self._rows[self.shape][1][self.ple_pool.layer_map[layer_id]]

    def commit_after_verify(self, batch, accept_lens: torch.Tensor) -> None:
        """The whole post-verify state commit (``spec_utils.commit_mamba_states_after_verify``) without a read of
        the card: every request's GDN state, n-gram conv window and history after its last accepted token (step
        accept_lens - 1 of the chain), and with radix tracking the step whose length lands on the track grid into
        the request's track slot. The n-gram history is on the host, so its commit waits for the next access
        (``NGramPool.defer_commit``)."""
        from sglang.srt.runtime_context import mamba_track_grid

        pool = self.pool
        accept = accept_lens.long()
        slots = pool.get_mamba_indices(batch.req_pool_indices).long()
        targets = [(slots, accept - 1)]
        if batch.mamba_track_indices is not None:
            interval = mamba_track_grid(batch.tree_cache.page_size)
            before = batch.seq_lens.long()
            after = before + accept
            crossed = (before // interval) != (after // interval)
            step = (after // interval * interval - before - 1).clamp_min(0)
            targets.append((batch.mamba_track_indices.long(), torch.where(crossed, step, torch.full_like(step, -1))))
        for dst, step in targets:
            self.commit(dst, step)
            self._commit_ple(dst, step)
            pool.ngram_pool.defer_commit(dst, step)

    def _commit_ple(self, dst: torch.Tensor, step: torch.Tensor) -> None:
        """The n-gram layer's conv window from the pool's per-step buffer [layers, requests, width, ...]."""
        state, steps = self.ple_pool.conv_state, self.ple_pool.intermediate_conv_state
        requests, width = self.shape
        layers = torch.arange(state.shape[0], device=step.device).view(-1, 1)
        batch = torch.arange(requests, device=step.device).view(1, -1)
        keep = (step >= 0).view(1, -1)
        src = ((layers * steps.shape[1] + batch) * steps.shape[2] + step.clamp_min(0).view(1, -1)).reshape(-1)
        # A row with nothing to keep writes its layer's reserved slot 0.
        dst = torch.where(keep, layers * state.shape[1] + dst.view(1, -1), layers * state.shape[1]).reshape(-1)
        state.view(-1, *state.shape[2:]).index_copy_(0, dst, steps.view(-1, *steps.shape[3:]).index_select(0, src))

    def commit(self, slots: torch.Tensor, last: torch.Tensor, track_slots=None, steps_to_track=None) -> None:
        """Every GDN layer's state after request b's last accepted token (step ``last[b]``) into its slot; with
        radix tracking, the step on the track grid (``steps_to_track[b]``, -1: none) into the track slot."""
        requests, width = self.shape
        targets = [(slots, last)]
        if track_slots is not None:
            targets.append((track_slots, steps_to_track))
        layers = torch.arange(self.layers, device=last.device).view(-1, 1)
        batch = torch.arange(requests, device=last.device).view(1, -1)
        slots_per_layer = self.temporal.shape[1]
        for dst, step in targets:
            step = step.long().view(1, -1)
            keep = (step >= 0).expand(self.layers, -1).reshape(-1)
            src = ((layers * self.requests + batch) * width + step.clamp_min(0)).reshape(-1)
            dst = (layers * slots_per_layer + dst.long().view(1, -1)).reshape(-1)
            # A row with nothing to keep rewrites its own source row's slot 0 (the reserved, never read slot).
            dst = torch.where(keep, dst, layers.expand(-1, requests).reshape(-1) * slots_per_layer)
            self.temporal.view(-1, *self.temporal.shape[2:]).index_copy_(0, dst, self.ssm.index_select(0, src))
            self.conv_pool.view(-1, *self.conv_pool.shape[2:]).index_copy_(0, dst, self.conv.index_select(0, src))


def _decode_step_tensors() -> tuple:
    """A Gaudi decode step's per-step tensors held by the attention backends: the GDN slot indices (none for the MTP
    draft, whose backend is QSA alone)."""
    linear = getattr(get_attn_backend(), "linear_attn_backend", None)
    return () if linear is None else (linear.forward_metadata.mamba_cache_indices,)


ALL_DECODER_LAYER_TYPES = {
    "attention": Qwen4ExpAttentionDecoderLayer,
    "full_attention": Qwen4ExpAttentionDecoderLayer,
    "linear_attention": Qwen4ExpLinearDecoderLayer,
}


class Qwen4ExpModel(Qwen3_5ForCausalLM):
    decoder_layer_types = ALL_DECODER_LAYER_TYPES

    def _build_embed_tokens(self, config: Qwen4ExpTextConfig) -> nn.Module:
        if not self.pp_group.is_first_rank:
            return PPMissingLayer()
        return VocabParallelEmbedding(
            config.vocab_size,
            config.hidden_size,
            org_num_embeddings=config.vocab_size,
            use_attn_tp_group=is_dp_attention_enabled(),
        )

    def __init__(
        self,
        config: Qwen4ExpTextConfig,
        quant_config: Optional[QuantizationConfig] = None,
        prefix: str = "",
        is_nextn: bool = False,
    ) -> None:
        super().__init__(config, quant_config, prefix, is_nextn)
        self.hc_count = config.hc_count
        self.hidden_size = config.hidden_size
        self.has_ple = any(
            self.layers[layer_id].ple is not None
            for layer_id in range(self.start_layer, self.end_layer)
        )
        self.ple_ngram_size = int(config.ngram_size) if self.has_ple else None
        self.ple_ngram_eos_token_id = (
            int(config.eos_token_id) if self.ple_ngram_size is not None else None
        )
        if hasattr(self, "norm"):
            delattr(self, "norm")
        hc_config = HyperConnectionConfig(
            hc_count=self.hc_count,
            hidden_size=self.hidden_size,
            params_dtype=torch.bfloat16,
            hc_lowrank=config.hc_lowrank,
            rms_norm_eps=config.rms_norm_eps,
            hc_per_branch_norm=True,
        )
        self.hyper_connection_mixer = (
            GatedResidual(hc_config, use_combine=False)
            if self.pp_group.is_last_rank
            else PPMissingLayer()
        )

    def _init_hpu_execution(self, is_nextn: bool) -> None:
        # The Qwen3.5 decode replay and AOT recipes describe Qwen3.5 layers (pre-norm
        # residuals, dense MLP), not these.
        if envs.SGLANG_HPU_QWEN38_AOT_DIR.get() is not None:
            raise NotImplementedError(
                "Qwen4 has no AOT recipes on Gaudi; unset SGLANG_HPU_QWEN38_AOT_DIR"
            )
        self._compile_decode_parts_for_hpu()

    def _compile_decode_parts_for_hpu(self) -> None:
        """The tensor-in, tensor-out parts of a decode step (``_forward_hpu_decode``), compiled for Gaudi. Prefill
        runs the same layers eagerly: its shapes follow the prompt and it is bound by arithmetic, not op count."""
        from sglang.srt.hardware_backend.hpu import moe_bf16
        from sglang.srt.hardware_backend.hpu.regional_compile import compile_parts, compiles

        self._hpu_verify = None
        # The replayed decode step is two programs: the layers before the first n-gram layer, which read nothing the
        # host makes, and the rest (``_replay_decode``).
        layer_ids = range(self.start_layer, self.end_layer)
        ple_layers = [i for i in layer_ids if getattr(self.layers[i], "ple", None) is not None]
        self._head_end = ple_layers[0] if ple_layers else self.start_layer
        self._decode_replay_head = None
        layers = [layer for layer in self.layers if not isinstance(layer, PPMissingLayer)]
        parts = []
        for layer in layers:
            moe_bf16.bind(layer.mlp.experts)
            parts += [(layer, ("hpu_hyper_input",))]
            parts += [(layer, ("hpu_decode_step",))]
            parts += [(layer, ("hpu_prefill_project", "hpu_prefill_output"))]
            if isinstance(layer, Qwen4ExpAttentionDecoderLayer):
                parts += [(layer.indexer, ("hpu_prefill_compressed",))]
            if layer.ple is not None:
                parts += [(layer, ("hpu_verify_hyper_input",))]
            if isinstance(layer, Qwen4ExpLinearDecoderLayer):
                parts += [(layer, ("hpu_verify_step",))]
        parts += [(self, ("hpu_final_mix",))]
        compile_parts(parts, boundaries=(RadixAttention, RadixLinearAttention))
        if compiles() and self.pp_group.world_size == 1:
            from sglang.srt.hardware_backend.hpu.dsv4.step_replay import ProgramReplay

            # The step is recorded twice a batch size and from then on launched from Rust, with no Python between
            # two launches (``Qwen3_5ForCausalLM._compile_layers_for_hpu``). Not stored: the store's code identity
            # covers other sources.
            self._decode_replay = ProgramReplay(
                "qwen4-decode",
                self._decode_program,
                # Rows, request-table width (``HPUQwenSparseAttnBackend.decode_width``), rows a request and the
                # rows' length shift (decode, verify or draft extend).
                lambda args: (args[0].shape[0], args[5], args[6], args[7]),
                self,
                store=False,
                report=lambda: "",
            )
            if self._head_end > self.start_layer:
                # The layers before the first n-gram layer need nothing from the host, so they are their own program,
                # launched before the step's tokens come back for the n-gram rows (``_replay_decode``).
                self._decode_replay_head = ProgramReplay(
                    "qwen4-decode-head",
                    self._decode_program_head,
                    lambda args: (args[0].shape[0], args[4], args[5], args[6]),
                    self,
                    store=False,
                    report=lambda: "",
                )

    def _replay_decode(self, hidden_states, input_ids, positions, forward_batch):
        """A decode step - or a speculative chain's rows (target verify, the draft's extend) as decode rows - as the
        replayed program. Everything the host does for the step happens here, outside the program: the n-gram rows
        are gathered before it and the history is committed after it."""
        from sglang.srt.layers.attention.qsa.glue import resolve_qsa_sparse_backend

        if self.layers_to_capture:
            raise NotImplementedError("the Gaudi Qwen4 decode program has no captured layers")
        attention = next(layer for layer in self.layers if isinstance(layer, Qwen4ExpAttentionDecoderLayer))
        sparse = resolve_qsa_sparse_backend(get_attn_backend())
        mode = forward_batch.forward_mode
        requests = forward_batch.req_pool_indices.shape[0]
        rows_per_request = hidden_states.shape[0] // requests
        has_state = any(isinstance(layer, Qwen4ExpLinearDecoderLayer) for layer in self.layers)
        verify = None
        if mode.is_decode():
            # The backend's lengths: an MTP draft step's differ from its forward batch's (step i is i + 1 tokens on).
            seq_lens, seq_lens_cpu = sparse.decode_lengths
            shift = 0
        elif mode.is_target_verify() or mode.is_draft_extend_v2():
            if rows_per_request * requests != hidden_states.shape[0]:
                raise RuntimeError("a Gaudi speculative program takes the same number of rows a request")
            seq_lens, seq_lens_cpu = forward_batch.seq_lens, forward_batch.seq_lens_cpu
            # Row j of a verify is at seq_len + j; a draft extend's lengths already count its rows.
            shift = 1 if mode.is_target_verify() else 1 - rows_per_request
            if has_state:
                if not mode.is_target_verify():
                    raise NotImplementedError("only the target verifies a chain through GDN layers")
                if self._hpu_verify is None:
                    self._hpu_verify = _HPUVerifyState()
                verify = self._hpu_verify
                verify.begin(requests, rows_per_request)
        else:
            raise NotImplementedError(f"no Gaudi Qwen4 program for {mode.name}")
        longest = int(seq_lens_cpu.max()) + shift + rows_per_request - 1
        if longest > attention.rotary_emb.cos_sin_cache.shape[0]:
            raise ValueError("a decode position is past the RoPE cache")
        for layer in self.layers:
            if isinstance(layer, Qwen4ExpLinearDecoderLayer):
                layer.hpu_state_offset()
        width = sparse.decode_width(longest)
        step_tensors = (seq_lens, *_decode_step_tensors())
        ple_read = None
        if self.has_ple and mode.is_decode():
            # The step's tokens (the last step's samples) leave for the host now, queued behind that step; the head
            # layers are queued behind the copy and run while the host makes the n-gram rows.
            ple_read = _start_ple_decode_read(input_ids, forward_batch)
            ple_batch = None
        else:
            ple_batch = self._prepare_ple(input_ids, forward_batch)
        if self._decode_replay_head is not None:
            (hidden_states,) = self._decode_replay_head(
                hidden_states, positions, forward_batch, step_tensors, width, rows_per_request, shift, verify
            )
        # The rows land in buffers of fixed address, so the program is bound before they exist.
        ple_layers = [(index, layer.ple.ple_embedding) for index, layer in enumerate(self.layers)
                      if layer.ple is not None]
        ple_rows = {index: self._ple_rows_buffer(index, embedding, hidden_states.shape[0]) for index, embedding
                    in ple_layers}
        launch = self._decode_replay.prepare(
            hidden_states, positions, forward_batch, ple_rows, step_tensors, width, rows_per_request, shift, verify
        )
        if ple_read is not None:
            ple_batch = _finish_ple_decode_read(
                ple_read, ngram_size=self.ple_ngram_size, ngram_eos_token_id=self.ple_ngram_eos_token_id
            )
        output = launch(
            host_copies=[(embedding.decode_rows(ple_batch, ple_rows[index]), ple_rows[index]) for index, embedding
                         in ple_layers]
        )
        if verify is not None:
            _commit_ple_verify_history(ple_batch)
        else:
            _commit_ple_batch(ple_batch, forward_batch)
        if has_state and mode.is_decode():
            # The MTP draft (attention only) has no state to track; a verify's is tracked by its commit.
            _track_decode_states(forward_batch)
        return output

    def _decode_program(
        self, hidden_states, positions, forward_batch, ple_rows, step_tensors, width, rows_per_request, shift, verify
    ):
        # step_tensors: the per-step tensors the layers read off the backends, passed so the replay re-points them
        # each call. A per-step tensor made outside the program must be one of its arguments.
        from sglang.srt.layers.attention.qsa.glue import resolve_qsa_sparse_backend

        qsa_plan = resolve_qsa_sparse_backend(get_attn_backend()).plan_decode(
            step_tensors[0], forward_batch.req_pool_indices, width, rows_per_request, shift
        )
        residual = None
        for index in range(self._head_end, self.end_layer):
            hidden_states, residual = self.layers[index](
                positions=positions,
                hidden_states=hidden_states,
                residual=residual,
                forward_batch=forward_batch,
                ple_batch=None,
                ple_rows=ple_rows.get(index),
                qsa_plan=qsa_plan,
                hpu_verify=verify,
            )
        return self.hpu_final_mix(hidden_states), hidden_states

    def _decode_program_head(
        self, hidden_states, positions, forward_batch, step_tensors, width, rows_per_request, shift, verify
    ):
        """The layers before the first n-gram layer: no attention (no sparse plan) and nothing made by the host."""
        residual = None
        for index in range(self.start_layer, self._head_end):
            layer = self.layers[index]
            if not isinstance(layer, Qwen4ExpLinearDecoderLayer):
                raise NotImplementedError("the Gaudi Qwen4 decode head runs GDN layers only")
            hidden_states, residual = layer._forward_hpu_decode(
                hidden_states, residual, forward_batch, None, None, verify
            )
        if residual is not None:
            raise RuntimeError("a Qwen4 decode head hands on whole streams, without a residual")
        return (hidden_states,)

    def _ple_rows_buffer(self, index: int, embedding, rows: int) -> torch.Tensor:
        """The card buffer an n-gram layer's rows of a step land in, two a shape used in turn: one is written again
        only after the step that read it is done (the step in between waited for its own tokens behind it)."""
        buffers = self.__dict__.setdefault("_ple_rows_buffers", {})
        ring = buffers.get((index, rows))
        if ring is None:
            device = embedding.ngram_embedding.weight_scale.device
            ring = buffers[(index, rows)] = [
                torch.empty((rows, embedding.ngram_embed_dim), dtype=torch.bfloat16, device=device) for _ in range(2)
            ]
        ring.append(ring.pop(0))
        return ring[0]

    def _prepare_ple(self, input_ids, forward_batch):
        if not self.has_ple:
            return None
        return _prepare_ple_batch(
            input_ids,
            forward_batch,
            ngram_size=self.ple_ngram_size,
            ngram_eos_token_id=self.ple_ngram_eos_token_id,
        )

    def _hpu_aot_decode(self):
        """The ahead-of-time decode (``SGLANG_HPU_QWEN4_AOT_DIR`` with decode recipes), else None (the replayed step)."""
        directory = os.environ.get("SGLANG_HPU_QWEN4_AOT_DIR")
        if not directory or os.environ.get("SGLANG_HPU_QWEN4_AOT_CHECK") == "1":
            return None
        aot = getattr(self, "_aot_decode", None)
        if aot is None:
            from sglang.srt.hardware_backend.hpu.aot_qwen4 import Qwen4AotDecode
            from sglang.srt.runtime_context import get_server_args

            aot = self._aot_decode = Qwen4AotDecode(self, directory, get_server_args().model_path)
        return aot if aot.available() else None

    def _hpu_aot_prefill(self, forward_batch):
        """The ahead-of-time prefill (``SGLANG_HPU_QWEN4_AOT_DIR``) for an extend batch (with image features too: the
        merged input embeddings replace the recipe's lookup), else None (the compiled layer parts;
        ``SGLANG_HPU_QWEN4_AOT_CHECK`` compares the two a layer at a time instead)."""
        directory = os.environ.get("SGLANG_HPU_QWEN4_AOT_DIR")
        if not directory or os.environ.get("SGLANG_HPU_QWEN4_AOT_CHECK") == "1":
            return None
        aot = getattr(self, "_aot_prefill", None)
        if aot is None:
            from sglang.srt.hardware_backend.hpu.aot_qwen4 import Qwen4AotPrefill
            from sglang.srt.runtime_context import get_server_args

            aot = self._aot_prefill = Qwen4AotPrefill(self, directory, get_server_args().model_path)
        return aot

    def hpu_final_mix(self, hc_hidden_states: torch.Tensor) -> torch.Tensor:
        """The streams mixed into the model's output; tensors only, so Gaudi compiles it."""
        hidden_states, _ = self.hyper_connection_mixer.mix(hc_hidden_states)
        return hidden_states

    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        forward_batch: ForwardBatch,
        inputs_embeds: Optional[torch.Tensor] = None,
        pp_proxy_tensors: Optional[PPProxyTensors] = None,
    ) -> Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor], PPProxyTensors]:
        if self.pp_group.is_first_rank:
            if inputs_embeds is not None:
                hidden_states = inputs_embeds
            else:
                hidden_states = self.embed_tokens(input_ids)
            residual = None
        else:
            assert pp_proxy_tensors is not None
            hidden_states = pp_proxy_tensors["hidden_states"]
            # Only the first stage embeds multimodal inputs; the last stage needs
            # them for the MTP draft prefill, so relay them with the hidden states.
            mm_input_embeds = pp_proxy_tensors.tensors.get("mm_input_embeds")
            if mm_input_embeds is not None:
                forward_batch.mm_input_embeds = mm_input_embeds
            # The hyper-connection streams ride in the widened hidden state;
            # there is no separate residual at a PP boundary (hc_hidden_size contract).
            residual = None

        if self._decode_replay is not None and forward_batch.forward_mode.is_decode():
            aot = self._hpu_aot_decode()
            if aot is not None:
                # The step from the recipes compiled ahead of time (hardware_backend/hpu/aot_qwen4.py).
                from sglang.srt.layers.attention.qsa.glue import resolve_qsa_sparse_backend

                seq_lens, seq_lens_cpu = resolve_qsa_sparse_backend(get_attn_backend()).decode_lengths
                ple_batch, hidden, hc = aot.decode(input_ids, positions, forward_batch, seq_lens, seq_lens_cpu)
                _commit_ple_batch(ple_batch, forward_batch)
                _track_decode_states(forward_batch)
                return hidden, hc
        if self._decode_replay is not None and (
            forward_batch.forward_mode.is_decode()
            or forward_batch.forward_mode.is_target_verify()
            or forward_batch.forward_mode.is_draft_extend_v2()
        ):
            return self._replay_decode(hidden_states, input_ids, positions, forward_batch)
        _profile_start = None
        if _is_hpu and forward_batch.forward_mode.is_extend():
            from sglang.srt.hardware_backend.hpu import prefill_profile

            if prefill_profile.ENABLED:
                if not getattr(self, "_prefill_profile_installed", False):
                    prefill_profile.install(self)
                    self._prefill_profile_installed = True
                _profile_start = prefill_profile.begin()
        ple_batch = self._prepare_ple(input_ids, forward_batch)
        hpu_prefill = None
        if os.environ.get("SGLANG_HPU_QWEN4_AOT_CHECK") == "1":
            from sglang.srt.hardware_backend.hpu import aot_qwen4

            aot_qwen4._CHECK["model"] = self
        if (
            self._decode_replay is not None
            and forward_batch.forward_mode.is_extend()
            and hidden_states.shape[0] > 0
            and self.pp_group.world_size == 1
        ):
            # The layers' compiled prefill parts run on the rows padded to a bucket (prefill_buckets).
            from sglang.srt.hardware_backend.hpu.prefill_buckets import PrefillRows, pad_rows

            if self.layers_to_capture:
                raise NotImplementedError("the Gaudi Qwen4 prefill parts have no captured layers")
            aot = self._hpu_aot_prefill(forward_batch)
            if aot is not None:
                # Every layer from the recipes compiled ahead of time (hardware_backend/hpu/aot_qwen4.py).
                # The multimodal routine passes the merged input embeddings (image features at their placeholder rows;
                # it clears forward_batch.mm_inputs before this runs, so that flag cannot tell): they replace the
                # recipe's lookup. Text rows are the same lookup either way.
                hidden_states, hc_hidden_states = aot.prefill(input_ids, positions, forward_batch, ple_batch, inputs_embeds)
                _commit_ple_batch(ple_batch, forward_batch)
                return hidden_states, hc_hidden_states
            hpu_prefill = PrefillRows.of(positions)
            hidden_states = pad_rows(hidden_states, hpu_prefill.rows)
        if _is_hpu and forward_batch.forward_mode.is_decode() and forward_batch.mamba_track_mask is not None:
            raise NotImplementedError("a Gaudi Qwen4 decode step tracks state for the prefix cache only when replayed")
        aux_hidden_states = []
        for i in range(self.start_layer, self.end_layer):
            layer = self.layers[i]
            if i + 1 < self.end_layer:
                next_ple = self.layers[i + 1].ple
                if next_ple is not None:
                    next_ple.start_prefetch(ple_batch, forward_batch)
            with get_global_expert_distribution_recorder().with_current_layer(i):
                hidden_states, residual = layer(
                    positions=positions,
                    hidden_states=hidden_states,
                    residual=residual,
                    forward_batch=forward_batch,
                    ple_batch=ple_batch,
                    hpu_prefill=hpu_prefill,
                    captured_last_layer_outputs=(
                        aux_hidden_states
                        if getattr(layer, "_is_layer_to_capture", False)
                        else None
                    ),
                )

        _commit_ple_batch(ple_batch, forward_batch)

        if not self.pp_group.is_last_rank:
            proxy_tensors = {"hidden_states": hidden_states}
            if forward_batch.mm_input_embeds is not None:
                proxy_tensors["mm_input_embeds"] = forward_batch.mm_input_embeds
            return PPProxyTensors(proxy_tensors)

        if hpu_prefill is not None:
            tokens = hpu_prefill.tokens
            hc_hidden_states = hidden_states[:tokens]
            hidden_states = self.hpu_final_mix(hidden_states)[:tokens]
        else:
            hc_hidden_states = hidden_states
            hidden_states, _ = self.hyper_connection_mixer.mix(hidden_states)
        if _profile_start is not None:
            prefill_profile.end(_profile_start, int(input_ids.shape[0]))
        if not forward_batch.forward_mode.is_idle():
            return hidden_states, hc_hidden_states

        if len(aux_hidden_states) == 0:
            return hidden_states
        return hidden_states, aux_hidden_states


class Qwen4ExpVLModel(Qwen4ExpModel):
    def __init__(
        self,
        config: Qwen4ExpTextConfig,
        quant_config: Optional[QuantizationConfig] = None,
        prefix: str = "",
    ) -> None:
        super().__init__(config=config, quant_config=quant_config, prefix=prefix)
        self.last_hc_hidden_states = None

    def get_input_embeddings(self) -> nn.Module:
        return self.embed_tokens

    @torch.no_grad()
    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        forward_batch: ForwardBatch,
        input_embeds: Optional[torch.Tensor] = None,
        pp_proxy_tensors: Optional[Any] = None,
        input_deepstack_embeds: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        self.last_hc_hidden_states = None
        # mm routine passes input_ids=None; PLE needs the real ids.
        if input_ids is None:
            input_ids = forward_batch.input_ids
        model_output = super().forward(
            input_ids=input_ids,
            positions=positions,
            forward_batch=forward_batch,
            inputs_embeds=input_embeds,
            pp_proxy_tensors=pp_proxy_tensors,
        )
        if isinstance(model_output, PPProxyTensors):
            return model_output
        if isinstance(model_output, tuple):
            hidden_states, self.last_hc_hidden_states = model_output
            return hidden_states
        return model_output


class Qwen4ExpForConditionalGeneration(Qwen3VLForConditionalGeneration):
    packed_modules_mapping = Qwen3_5ForCausalLM.packed_modules_mapping
    hf_to_sglang_mapper = None

    @staticmethod
    def shared_experts_fusion_disable_reason(hf_config, quant_config):
        return Qwen4ExpVLModel.shared_experts_fusion_disable_reason(
            hf_config, quant_config
        )

    def __init__(
        self,
        config: Qwen4ExpConfig,
        quant_config: Optional[QuantizationConfig] = None,
        prefix: str = "",
        language_model_cls=Qwen4ExpVLModel,
    ) -> None:
        super().__init__(config, quant_config, prefix, language_model_cls)
        rope_config = getattr(self.config, "rope_parameters", None) or getattr(
            self.config, "rope_scaling", {}
        )
        self.is_mrope_enabled = (
            "mrope_section" in rope_config and not self.language_model_only
        )
        self.deepstack_visual_indexes = (
            self.visual.deepstack_visual_indexes if self.visual is not None else []
        )

    def hpu_warm_prefill(self, model_runner) -> None:
        """Compile every Gaudi prefill graph before serving (``hardware_backend/hpu/prefill_warm.py``); a no-op
        where the prefill parts are not compiled (another device, the lazy frontend, pipeline stages)."""
        model = self.model
        if getattr(model, "_decode_replay", None) is None or model.pp_group.world_size != 1:
            return
        if os.environ.get("SGLANG_HPU_QWEN4_AOT_DIR"):
            # The prefill runs the recipes compiled ahead of time (aot_qwen4.py); the compiled layer parts serve
            # only batches with image features, which compile on first use.
            return
        from sglang.srt.hardware_backend.hpu import prefill_warm

        prefill_warm.warm(model, model_runner)

    def get_embed_and_head(self):
        embed = self.model.embed_tokens.weight if self.pp_group.is_first_rank else None
        head = self.lm_head.weight if self.pp_group.is_last_rank else None
        return embed, head

    @torch.no_grad()
    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        forward_batch: ForwardBatch,
        get_embedding: bool = False,
        pp_proxy_tensors: Optional[PPProxyTensors] = None,
    ):
        output = super().forward(
            input_ids=input_ids,
            positions=positions,
            forward_batch=forward_batch,
            get_embedding=get_embedding,
            pp_proxy_tensors=pp_proxy_tensors,
        )
        hc_hidden_states = self.model.last_hc_hidden_states
        if hc_hidden_states is not None and isinstance(output, LogitsProcessorOutput):
            output.hidden_states = hc_hidden_states
        return output

    def _load_qwen4_exp_ple_buffer(
        self,
        name: str,
        loaded_weight: torch.Tensor,
        buffers: dict,
        loaded_buffers: Set[str],
    ) -> bool:
        if ".ple.ple_embedding." not in name:
            return False
        buffer_name = name.rsplit(".", 1)[-1]
        if buffer_name.startswith("hashstats_"):
            return True
        if buffer_name == "token_lookup":
            return True
        if buffer_name not in {
            "layer_multipliers",
            "ngram_heads_offsets",
            "ngram_heads_vocab_sizes",
            "weight_scale",
        }:
            return False
        buffer = buffers.get(name)
        if buffer is None:
            return False
        if buffer.shape != loaded_weight.shape:
            raise ValueError(
                f"Shape mismatch for {name}: expected {tuple(buffer.shape)}, "
                f"got {tuple(loaded_weight.shape)}"
            )
        buffer.copy_(loaded_weight.to(device=buffer.device, dtype=buffer.dtype))
        loaded_buffers.add(name)
        return True

    def load_weights(self, weights: Iterable[Tuple[str, torch.Tensor]]):
        stacked_params_mapping = [
            ("qkv_proj", "q_proj", "q"),
            ("qkv_proj", "k_proj", "k"),
            ("qkv_proj", "v_proj", "v"),
            ("gate_up_proj", "gate_proj", 0),
            ("gate_up_proj", "up_proj", 1),
            # Checkpoints use the qwen3.5 head-first in_proj layout,
            # matching Qwen3_5GatedDeltaNet's forward, not qwen3-next's group-first.
            ("in_proj_qkvz.", "in_proj_qkv.", (0, 1, 2)),
            ("in_proj_qkvz.", "in_proj_z.", 3),
            ("in_proj_ba.", "in_proj_b.", 0),
            ("in_proj_ba.", "in_proj_a.", 1),
        ]

        num_experts = getattr(self.config, "num_experts", None)
        # A fused shared expert lives in routed slot `num_experts`, so the
        # mapping has to cover one more expert than the config declares.
        num_fused_shared_experts = 0
        if _use_aiter:
            for module in self.modules():
                fused = getattr(module, "num_fused_shared_experts", 0)
                if fused:
                    num_fused_shared_experts = fused
                    break
        expert_params_mapping = (
            FusedMoE.make_expert_params_mapping(
                ckpt_gate_proj_name="gate_proj",
                ckpt_down_proj_name="down_proj",
                ckpt_up_proj_name="up_proj",
                num_experts=num_experts + num_fused_shared_experts,
            )
            if num_experts is not None
            else []
        )
        fused_expert_params_mapping = [
            ("experts.w13_weight", "experts.gate_up_proj", 0, "w1"),
            ("experts.w2_weight", "experts.down_proj", 0, "w2"),
        ]
        ignore_suffixes = (
            ".bias",
            "_bias",
            ".k_scale",
            "_k_scale",
            ".v_scale",
            "_v_scale",
            ".weight_scale_inv",
            "_weight_scale_inv",
            ".input_scale_inv",
            "_input_scale_inv",
            "_weight_scale",
            "_input_scale",
        )

        def load_fused_expert_weights(
            name: str,
            params_dict: dict,
            loaded_weight: torch.Tensor,
            shard_id: str,
            num_experts: int,
        ) -> bool:
            if name not in params_dict:
                return False
            param = params_dict[name]
            weight_loader = param.weight_loader
            for expert_id in range(num_experts):
                weight_loader(
                    param,
                    loaded_weight[expert_id],
                    name,
                    shard_id,
                    expert_id,
                )
            return True

        def copy_ple_rows_to_tp_embedding(
            emb, loaded_weight: torch.Tensor, row_start: int, row_end: int
        ) -> None:
            tp_start = emb.shard_indices.org_vocab_start_index
            tp_end = emb.shard_indices.org_vocab_end_index
            ov_start = max(row_start, tp_start)
            ov_end = min(row_end, tp_end)
            if ov_start < ov_end:
                local_start = ov_start - tp_start
                src_start = ov_start - row_start
                n_rows = ov_end - ov_start
                emb.weight.data[local_start : local_start + n_rows].copy_(
                    loaded_weight[src_start : src_start + n_rows].to(
                        device=emb.weight.device, dtype=emb.weight.dtype
                    )
                )

        def load_qwen4_exp_ple_shard(name: str, loaded_weight: torch.Tensor) -> bool:
            if ".ngram_embedding.shard_" not in name:
                return False
            import re

            match = re.search(r"\.ngram_embedding\.shard_(\d+)\.weight$", name)
            if not match:
                return False
            shard_idx = int(match.group(1))
            mod_prefix = name[: name.index(".ngram_embedding.shard_")]
            ple_mod = ple_modules.get(mod_prefix)
            if ple_mod is None:
                return False
            emb = ple_mod.ngram_embedding
            if (
                loaded_weight.dtype == torch.float8_e4m3fn
                and emb.weight.dtype != torch.float8_e4m3fn
            ):
                if isinstance(emb, Qwen4ExpPinnedHostEmbedding):
                    # offload gathers from pinned host memory; a swapped-in
                    # pageable tensor would fault in the Triton kernel.
                    raise ValueError(
                        "fp8 PLE auto-switch is unsupported with "
                        "ple_offload_embedding; set "
                        'text_config.ple_embedding_dtype="float8_e4m3fn" instead'
                    )
                logger.info(
                    "PLE embedding switched to fp8 storage: %s (%s)",
                    mod_prefix,
                    tuple(emb.weight.data.shape),
                )
                old_weight_data = emb.weight.data
                # StartupWeightLoadManager enforces tensor identity/dtype; this
                # swap breaks that contract if the model is ever enrolled.
                emb.weight = torch.nn.Parameter(
                    torch.empty_like(old_weight_data, dtype=torch.float8_e4m3fn),
                    requires_grad=False,
                )
                del old_weight_data
                # params_dict was snapshotted before the loop; drop the stale
                # entry or it pins the old bf16 storage until load end.
                params_dict.pop(f"{mod_prefix}.ngram_embedding.weight", None)
                torch.cuda.empty_cache()
            if (
                emb.weight.dtype == torch.float8_e4m3fn
                and loaded_weight.dtype != torch.float8_e4m3fn
            ):
                if not getattr(load_qwen4_exp_ple_shard, "_warned_downcast", False):
                    load_qwen4_exp_ple_shard._warned_downcast = True
                    logger.warning(
                        "PLE checkpoint shards are %s but the embedding storage "
                        "is fp8 (ple_embedding_dtype / fp8 quant config); "
                        "downcasting is lossy",
                        loaded_weight.dtype,
                    )
            shard_size = (
                emb.org_vocab_size + ple_num_sync_shards - 1
            ) // ple_num_sync_shards
            shard_start = shard_idx * shard_size
            actual_rows = loaded_weight.shape[0]
            shard_end = shard_start + actual_rows
            copy_ple_rows_to_tp_embedding(emb, loaded_weight, shard_start, shard_end)
            loaded_shard_params.add(f"{mod_prefix}.ngram_embedding.weight")
            return True

        params_dict = dict(self.named_parameters(remove_duplicate=False))
        buffers = dict(self.named_buffers())

        ple_modules = {
            mod_name: mod
            for mod_name, mod in self.named_modules()
            if isinstance(mod, Qwen4ExpNGramEmbedding)
        }
        text_config = getattr(self.config, "text_config", self.config)
        ple_num_sync_shards = int(
            getattr(
                text_config,
                "split_ngram_parts",
                getattr(self.config, "split_ngram_parts", 512),
            )
        )
        loaded_params: Set[str] = set()
        loaded_buffers: Set[str] = set()
        loaded_shard_params: Set[str] = set()
        skipped_visual_count = 0

        for name, loaded_weight in weights:
            if "rotary_emb.inv_freq" in name:
                continue
            if "mtp" in name:
                continue
            if "visual" in name and self.language_model_only:
                skipped_visual_count += 1
                continue
            if "language_model" in name:
                name = name.replace("model.language_model.", "model.")
            if ".self_attn." in name:
                name = name.replace(".self_attn", "")
            if name.endswith(".k_proj.k_scale"):
                name = name.replace(".k_proj.k_scale", ".attn.k_scale")
            elif name.endswith(".v_proj.v_scale"):
                name = name.replace(".v_proj.v_scale", ".attn.v_scale")

            layer_id = get_layer_id(name)
            if layer_id is not None and (
                layer_id < self.start_layer or layer_id >= self.end_layer
            ):
                continue

            if self._load_qwen4_exp_ple_buffer(
                name, loaded_weight, buffers, loaded_buffers
            ):
                continue
            if load_qwen4_exp_ple_shard(name, loaded_weight):
                continue
            if ".ple.ple_embedding.ngram_embedding." in name and name.endswith(
                ".weight"
            ):
                raise ValueError(
                    f"unsupported PLE weight layout (expected shard_N shards): {name}"
                )

            if (
                self.config.tie_word_embeddings
                and self.pp_group.is_last_rank
                and "model.embed_tokens.weight" in name
                and "lm_head.weight" in params_dict
            ):
                lm_head_param = params_dict["lm_head.weight"]
                weight_loader = getattr(
                    lm_head_param, "weight_loader", default_weight_loader
                )
                weight_loader(lm_head_param, loaded_weight)

            if (
                not self.pp_group.is_last_rank
                and "model.hyper_connection_mixer." in name
            ):
                continue

            if (
                _use_aiter
                and num_fused_shared_experts > 0
                and "mlp.shared_expert." in name
            ):
                # Map mlp.shared_expert.xx_proj to mlp.experts.{num_experts}.xx_proj
                name = name.replace(
                    "mlp.shared_expert.",
                    f"mlp.experts.{num_experts}.",
                )

            is_fused_expert = (
                "experts.gate_up_proj" in name or "experts.down_proj" in name
            )

            for param_name, weight_name, shard_id in stacked_params_mapping:
                if weight_name not in name:
                    continue
                if "visual" in name or "mlp.experts" in name:
                    continue
                mapped_name = name.replace(weight_name, param_name)
                if (
                    mapped_name.endswith(ignore_suffixes)
                    and mapped_name not in params_dict
                ):
                    continue
                if mapped_name not in params_dict:
                    continue
                param = params_dict[mapped_name]
                param.weight_loader(param, loaded_weight, shard_id)
                name = mapped_name
                break
            else:
                is_expert_weight = False
                current_expert_params_mapping = (
                    fused_expert_params_mapping
                    if is_fused_expert
                    else expert_params_mapping
                )
                for mapping in current_expert_params_mapping:
                    param_name, weight_name, expert_id, shard_id = mapping
                    if weight_name not in name:
                        continue
                    if "visual" in name or self.config.encoder_only:
                        continue
                    is_expert_weight = True
                    mapped_name = name.replace(weight_name, param_name)
                    if is_fused_expert:
                        if "experts.gate_up_proj" in name:
                            gate_weight, up_weight = loaded_weight.chunk(2, dim=-2)
                            if not load_fused_expert_weights(
                                mapped_name,
                                params_dict,
                                gate_weight,
                                "w1",
                                num_experts,
                            ):
                                raise KeyError(f"Parameter {mapped_name} not found")
                            if not load_fused_expert_weights(
                                mapped_name,
                                params_dict,
                                up_weight,
                                "w3",
                                num_experts,
                            ):
                                raise KeyError(f"Parameter {mapped_name} not found")
                        else:
                            if not load_fused_expert_weights(
                                mapped_name,
                                params_dict,
                                loaded_weight,
                                shard_id,
                                num_experts,
                            ):
                                raise KeyError(f"Parameter {mapped_name} not found")
                    else:
                        if (
                            mapped_name.endswith(ignore_suffixes)
                            and mapped_name not in params_dict
                        ):
                            continue
                        param = params_dict[mapped_name]
                        weight_loader = param.weight_loader
                        weight_loader(
                            param,
                            loaded_weight,
                            mapped_name,
                            shard_id=shard_id,
                            expert_id=expert_id,
                        )
                    name = mapped_name
                    break
                else:
                    if is_expert_weight:
                        continue
                    if "visual" in name:
                        name = name.replace("attn.qkv.", "attn.qkv_proj.")
                        name = name.replace("model.visual.", "visual.")
                    if name.endswith(ignore_suffixes) and name not in params_dict:
                        continue
                    if name.endswith("_scale") and name not in params_dict:
                        assert abs(loaded_weight.item() - 1.0) < 1e-6, (
                            f"Expected 1.0, got {loaded_weight.item()} in skipped {name}"
                        )
                        continue
                    if name in params_dict:
                        param = params_dict[name]
                        weight_loader = getattr(
                            param, "weight_loader", default_weight_loader
                        )
                        weight_loader(param, loaded_weight)
                    else:
                        logger.warning(
                            "Parameter %s not found while loading Qwen4-Exp VL weights",
                            name,
                        )
                        continue
            loaded_params.add(name)

        loaded_params.update(loaded_buffers)
        loaded_params.update(loaded_shard_params)

        if skipped_visual_count > 0:
            logger.info(
                f"[language_model_only] Qwen4 load_weights: skipped "
                f"{skipped_visual_count} visual weights"
            )

        for module in self.modules():
            if isinstance(module, Qwen3_5GatedDeltaNet):
                module.finalize_fused_in_proj()

        return loaded_params

    def precompile_kernels_after_loading(self) -> None:
        from sglang.srt.layers.quantization.unquant import precompile_splitk_tactics

        if _is_hpu:
            from sglang.srt.hardware_backend.hpu.route_topk import RouteTopK
            from sglang.srt.layers.moe.topk import TopK

            # Gaudi's hyper-connections are tensor ops: one GEMM for each mix's down projection and its combine's
            # inject gate (GatedResidual.fuse_inject_into_down), 80 fewer GEMM nodes a decode step.
            for module in list(self.modules()):
                if isinstance(module, GatedResidual) and hasattr(module, "block_inject_weight") and hasattr(
                    module, "input_mix_weight_down"
                ):
                    module.fuse_inject_into_down()
                # The fused GDN decode kernels' constants, from the loaded weights (the decode parts are compiled at
                # construction, before the weights exist).
                if isinstance(module, Qwen4ExpLinearDecoderLayer):
                    module.bind_hpu_gdn()
                # Decode-sized routers: top-k + softmax in one TPC kernel (hardware_backend/hpu/route_topk.py).
                if isinstance(getattr(module, "topk", None), TopK) and hasattr(module, "experts"):
                    module.topk = RouteTopK(module.topk, module.layer_id)

        if precompile_splitk_tactics():
            logger.info("Precompiled BF16 split-K GEMM tactics for Qwen4-Exp")

    @classmethod
    def get_model_config_for_expert_location(cls, config):
        text_config = getattr(config, "text_config", config)
        if getattr(text_config, "num_experts", None) is None:
            return None
        return ModelConfigForExpertLocation(
            num_layers=text_config.num_hidden_layers,
            num_logical_experts=text_config.num_experts,
            num_groups=None,
        )


EntryClass = [Qwen4ExpForConditionalGeneration]
