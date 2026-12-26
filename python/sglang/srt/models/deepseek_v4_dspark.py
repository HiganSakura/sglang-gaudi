from __future__ import annotations

import copy
import logging
from typing import Iterable, List, Optional, Tuple

import msgspec
import torch
import torch.nn.functional as F
from torch import nn

from sglang.kernels.ops.attention.dsv4 import fused_q_norm_rope, fused_rope_inplace
from sglang.kernels.ops.attention.dsv4.unified_kv_kernels.env_gate import (
    is_unified_kv_triton,
)
from sglang.kernels.ops.speculative.dspark.dspark_draft_model import (
    BuildStepLocal,
    CommitKvProj,
)
from sglang.srt.configs.deepseek_v4 import DeepSeekV4Config
from sglang.srt.distributed.device_communicators.vocab_gather import make_vocab_gather
from sglang.srt.environ import envs
from sglang.srt.layers.dp_attention import is_dp_attention_enabled
from sglang.srt.layers.layernorm import RMSNorm
from sglang.srt.layers.logits_processor import LogitsProcessorOutput
from sglang.srt.layers.moe.utils import is_shared_experts_fusion_disabled
from sglang.srt.layers.quantization.base_config import QuantizationConfig
from sglang.srt.layers.radix_attention import RadixAttention
from sglang.srt.layers.vocab_parallel_embedding import (
    ParallelLMHead,
    VocabParallelEmbedding,
)
from sglang.srt.mem_cache.deepseek_v4_memory_pool import DeepSeekV4TokenToKVPool
from sglang.srt.model_executor.forward_batch_info import ForwardBatch
from sglang.srt.model_executor.forward_context import get_token_to_kv_pool
from sglang.srt.model_executor.runner import get_is_capture_mode
from sglang.srt.model_loader.weight_utils import default_weight_loader
from sglang.srt.models.dbrx import ReplicatedLinear
from sglang.srt.models.deepseek_v4 import (
    DEEPSEEK_V4_STACKED_PARAMS_MAPPING,
    DeepseekV4DecoderLayer,
    DeepseekV4ForCausalLM,
    MqaAttentionBase,
    _apply_wo_a_bf16_matmul,
    _dequant_fp8_wo_a_streaming,
    hc_head_torch,
    make_hc_head_params,
)
from sglang.srt.models.dspark import (
    DSparkConfidenceHead,
    StepSampler,
    gather_and_crop_vocab,
    project_through_lm_head,
    run_markov_block,
)
from sglang.srt.runtime_context import (
    get_parallel,
    get_platform,
)
from sglang.srt.speculative.dspark_components.dspark_config import (
    get_dspark_sample_from_anchor,
    parse_dspark_draft_config,
)
from sglang.srt.speculative.ragged_verify import (
    RaggedVerifyMode,
    read_ragged_verify_mode,
)
from sglang.srt.utils import add_prefix, is_hpu, is_npu
from sglang.srt.utils.invariants import Bucket, InClosedRange, Invariant, expect

logger = logging.getLogger(__name__)

_PAD_NUM_HEADS = 64

# DSpark confidence is a per-token score that must stay in [0, 1].
_CONFIDENCE = Invariant(
    "dspark.model.confidence", Bucket.GUARD, InClosedRange(0.0, 1.0)
)
_is_npu = is_npu()
_is_hpu = is_hpu()
#: Rows a commit may hand the compiled KV-write program (a verify window is 6); more is a prefill's write.
_COMMIT_PROGRAM_MAX_ROWS = 8


def apply_rotary_emb(
    x: torch.Tensor, freqs_cis: torch.Tensor, inverse: bool = False
) -> torch.Tensor:
    y = x
    x = torch.view_as_complex(x.float().unflatten(-1, (-1, 2)))
    if inverse:
        freqs_cis = freqs_cis.conj()
    if x.ndim == 3:
        freqs_cis = freqs_cis.view(x.size(0), 1, x.size(-1))
    else:
        freqs_cis = freqs_cis.view(1, x.size(1), 1, x.size(-1))
    x = torch.view_as_real(x * freqs_cis).flatten(-2)
    y.copy_(x)
    return y


class DSparkAttention(MqaAttentionBase):
    def __init__(
        self,
        config: DeepSeekV4Config,
        layer_id: int,
        quant_config: Optional[QuantizationConfig] = None,
        prefix: str = "",
        alt_streams: Optional[List[torch.cuda.Stream]] = None,
    ) -> None:
        super().__init__(
            config,
            layer_id,
            quant_config,
            prefix,
            attn_tp_rank=get_parallel().attn_tp_rank,
            attn_tp_size=get_parallel().attn_tp_size,
            compress_ratio=0,
            fuse_wqa_wkv=False,
            wo_a_fp8=False,
            wo_a_keeps_quant_config=False,
            wo_b_reduce_results=True,
            rope_original_seq_len=0,
        )
        assert self.compress_ratio == 0, (
            "DSpark draft attention requires compress_ratio == 0."
        )
        self.window_size = int(
            getattr(config, "sliding_window", None) or config.window_size
        )

        self.attn = RadixAttention(
            self.n_local_heads,
            self.head_dim,
            self.softmax_scale,
            num_kv_heads=1,
            layer_id=layer_id,
            quant_config=quant_config,
            prefix=add_prefix("attn", prefix),
        )

        self._use_fast_kernel = envs.SGLANG_DSPARK_FAST_KERNEL.get()
        self.alt_streams = alt_streams
        self._multi_stream_bs_limit = 128 if get_platform().is_blackwell else 64
        if _is_npu:
            self.register_buffer(
                "_q_post_norm_weight",
                torch.ones(self.head_dim),
                persistent=False,
            )

    def kv_proj_only(self, x: torch.Tensor) -> torch.Tensor:
        kv, _ = self.wkv(x)
        return kv

    def _store_block_kv(
        self,
        *,
        kv: torch.Tensor,
        positions: torch.Tensor,
        forward_batch: ForwardBatch,
        attn_backend,
        pool: DeepSeekV4TokenToKVPool,
    ) -> None:
        orch = getattr(self, "_hpu_orchestrator", None)
        shared = getattr(self, "_hpu_shared_state", None)
        if orch is not None and shared is not None:
            # HPU: the fused norm+rope stores below are triton/FlashMLA kernels
            # and freqs_cis is None by design on Gaudi, so this takes the same
            # route as write_target_hidden_kv - norm, RoPE against the shared
            # state's real-valued swa_rotary bucket, then the rope-free write into
            # the orchestrator's own cache (STEP_LATENCY_NOTES.md 6.184-6.235).
            from sglang.srt.hardware_backend.hpu.dsv4.math import (
                _pack_swa_torch,
                apply_rope,
                rms_norm,
            )

            k = rms_norm(kv, self.kv_norm.weight.data, self.eps)
            k = apply_rope(
                k, positions, shared.rotary_bucket("swa_rotary", orch._rotary_length())
            )
            ring_rows = int(orch.swa.shape[0])
            tail = min(int(positions.numel()), ring_rows)
            if tail > 0:
                tail_positions = (
                    positions if tail == int(positions.numel()) else positions[-tail:]
                )
                tail_positions = tail_positions.remainder(ring_rows).long().contiguous()
                tail_k = (k if tail == int(k.shape[0]) else k[-tail:]).contiguous()
                orch.swa.index_copy_(0, tail_positions, _pack_swa_torch(tail_k))
            return
        if is_unified_kv_triton():
            # unified_kv: SWA K lives in the shared bf16 ring (swa_kv_pool is
            # None). Use the unified ring write target -- get_unified_swa_loc
            # recomputes it from live positions for multi-step draft decode.
            pool.set_unified_key_buffer_radix_fused_norm_rope(
                layer_id=self.layer_id,
                swa_loc=attn_backend.get_unified_swa_loc(forward_batch),
                kv=kv,
                kv_weight=self.kv_norm.weight.data,
                eps=self.eps,
                freqs_cis=self.freqs_cis,
                positions=positions,
            )
            return
        pool.set_swa_key_buffer_radix_fused_norm_rope(
            layer_id=self.layer_id,
            swa_loc=attn_backend.get_swa_out_cache_loc(forward_batch),
            kv=kv,
            kv_weight=self.kv_norm.weight.data,
            eps=self.eps,
            freqs_cis=self.freqs_cis,
            positions=positions,
        )

    def _compute_q(
        self,
        x: torch.Tensor,
        positions: torch.Tensor,
        q_out: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        q, _ = self.wq_a(x)
        q = self.q_norm(q)
        q, _ = self.wq_b(q)
        q = q.view(-1, self.n_local_heads, self.head_dim)
        _hpu_shared = getattr(self, "_hpu_shared_state", None)
        _hpu_orch = getattr(self, "_hpu_orchestrator", None)
        if _hpu_shared is not None and _hpu_orch is not None:
            # HPU: neither rope path below can run - both consume the complex
            # freqs_cis that Gaudi deliberately does not build (6.184, 6.236-6.238)
            # - so the rope goes through the real-valued table the target's HPU
            # attention uses, which the module was given at 6.190.
            from sglang.srt.hardware_backend.hpu.dsv4.math import (
                apply_rope,
                rms_norm,
            )

            if self.q_head_norm:
                q = rms_norm(q, self.q_norm.weight.data, self.eps)
            _table = _hpu_shared.rotary_bucket(
                "swa_rotary", _hpu_orch._rotary_length()
            )
            _rope = apply_rope(
                q[..., -self.rope_head_dim :].contiguous(), positions, _table
            )
            q = torch.cat([q[..., : -self.rope_head_dim], _rope], dim=-1)
            if q_out is None:
                return q
            q_out.copy_(q)
            return q_out
        if not self.q_head_norm:
            if self._use_fast_kernel and not _is_npu:
                fused_rope_inplace(
                    q[..., -self.rope_head_dim :],
                    None,
                    self.freqs_cis,
                    positions=positions,
                )
            else:
                apply_rotary_emb(
                    q[..., -self.rope_head_dim :], self.freqs_cis[positions]
                )
            if q_out is None:
                return q
            q_out.copy_(q)
            return q_out
        if self._use_fast_kernel:
            if q_out is None:
                q_out = torch.empty_like(q)
            fused_q_norm_rope(q, q_out, self.eps, self.freqs_cis, positions)
            return q_out
        else:
            if _is_npu:
                import torch_npu

                from sglang.srt.hardware_backend.npu.dsv4.dsv4_rope import (
                    Dsv4NpuRoPE,
                )

                q = torch_npu.npu_rms_norm(q, self._q_post_norm_weight, self.eps)[0]
                cos4, sin4 = Dsv4NpuRoPE.for_freqs(self.freqs_cis).get_cos_sin(
                    positions,
                    q.dtype,
                    view_4d=True,
                    inverse=False,
                    allow_build=True,
                    cache_dtype=torch.float32,
                )
                Dsv4NpuRoPE.apply_rotary_mul_inplace(
                    q,
                    None,
                    cos4,
                    sin4,
                    qk_nope_dim=q.shape[-1] - self.rope_head_dim,
                )
            else:
                q = q * torch.rsqrt(
                    q.float().square().mean(-1, keepdim=True) + self.eps
                ).to(q.dtype)
                apply_rotary_emb(
                    q[..., -self.rope_head_dim :], self.freqs_cis[positions]
                )
            if q_out is not None:
                q_out.copy_(q)
                return q_out
            return q

    def forward(
        self,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
        forward_batch: ForwardBatch,
    ) -> torch.Tensor:
        if _is_npu and forward_batch.forward_mode.is_idle():
            return torch.zeros_like(hidden_states)

        from sglang.srt.model_executor.forward_context import get_attn_backend

        pool = _resolve_dspark_pool()
        attn_backend = get_attn_backend()
        rd = self.rope_head_dim

        enable_multi_stream = (
            self.alt_streams is not None
            and get_is_capture_mode()
            and hidden_states.shape[0] <= self._multi_stream_bs_limit
        )

        q_padded: Optional[torch.Tensor] = None
        q_out: Optional[torch.Tensor] = None
        if self.n_local_heads < _PAD_NUM_HEADS:
            q_padded = hidden_states.new_empty(
                hidden_states.shape[0], _PAD_NUM_HEADS, self.head_dim
            )
            q_out = q_padded[:, : self.n_local_heads, :]

        if enable_multi_stream:
            current_stream = torch.cuda.current_stream()
            stream_kv = self.alt_streams[0]
            stream_kv.wait_stream(current_stream)
            with torch.cuda.stream(stream_kv):
                kv = self.kv_proj_only(hidden_states)
                self._store_block_kv(
                    kv=kv,
                    positions=positions,
                    forward_batch=forward_batch,
                    attn_backend=attn_backend,
                    pool=pool,
                )
            q = self._compute_q(hidden_states, positions, q_out=q_out)
            current_stream.wait_stream(stream_kv)
        else:
            kv = self.kv_proj_only(hidden_states)
            self._store_block_kv(
                kv=kv,
                positions=positions,
                forward_batch=forward_batch,
                attn_backend=attn_backend,
                pool=pool,
            )
            q = self._compute_q(hidden_states, positions, q_out=q_out)

        if q_padded is not None:
            q = q_padded
        # The sink must match the query's head count, and it cannot be obtained
        # at a wider one: _local_attn_sink early-returns self.attn_sink when
        # attn_tp_size == 1, and otherwise takes a prefix of a buffer that is
        # n_local_heads long.  So on the padded path the sink is extended with
        # zeros - safe because the padded heads' outputs are discarded below,
        # where the result is truncated back to n_local_heads
        # (STEP_LATENCY_NOTES.md 6.268-6.270).
        attn_sink = self._local_attn_sink()
        if q_padded is not None and attn_sink.shape[0] < _PAD_NUM_HEADS:
            attn_sink = torch.nn.functional.pad(
                attn_sink, (0, _PAD_NUM_HEADS - attn_sink.shape[0])
            )

        o = attn_backend.forward(
            q=q,
            k=kv,
            v=kv,
            layer=self.attn,
            forward_batch=forward_batch,
            compress_ratio=0,
            attn_sink=attn_sink,
            save_kv_cache=False,
            # The HPU backend needs the hidden row for the shape and the prefill
            # pass-through, and positions for the rope/ring; it distinguishes this
            # from the layer hook by the absence of ``module``
            # (STEP_LATENCY_NOTES.md 6.245-6.246).
            hidden_states=hidden_states,
            positions=positions,
            # The backend distinguishes this from the layer hook by module being
            # present with pre-projected q/k, and resolves the orchestrator from
            # it through the lazy binder (STEP_LATENCY_NOTES.md 6.245-6.255).
            module=self,
        )

        if o.shape[1] != self.n_local_heads:
            o = o[:, : self.n_local_heads, :]

        import os as _mk

        if _mk.environ.get("SGLANG_HPU_DSV41_PROBE"):
            print(
                "DSV4_SPAN after_attention dim=%r shape=%r" % (o.dim(), tuple(o.shape)),
                flush=True,
            )
        _hpu_shared_o = getattr(self, "_hpu_shared_state", None)
        _hpu_orch_o = getattr(self, "_hpu_orchestrator", None)
        if _mk.environ.get("SGLANG_HPU_DSV41_PROBE"):
            print(
                "DSV4_SPAN before_rope shared=%r orch=%r fast=%r"
                % (_hpu_shared_o is not None, _hpu_orch_o is not None,
                   self._use_fast_kernel),
                flush=True,
            )
        if _hpu_shared_o is not None and _hpu_orch_o is not None:
            # The output rope, on the same real-valued table as the query rope
            # above: fused_rope_inplace consumes the complex freqs_cis that Gaudi
            # does not build.  inverse=True is the output side, matching the
            # orchestrator's own _finish_output call
            # (STEP_LATENCY_NOTES.md 6.239, 6.272).
            from sglang.srt.hardware_backend.hpu.dsv4.math import apply_rope

            _table_o = _hpu_shared_o.rotary_bucket(
                "swa_rotary", _hpu_orch_o._rotary_length()
            )
            _roped = apply_rope(
                o[..., -rd:].contiguous(), positions, _table_o, inverse=True
            )
            o = torch.cat([o[..., :-rd], _roped], dim=-1)
        elif self._use_fast_kernel:
            fused_rope_inplace(
                o[..., -rd:], None, self.freqs_cis, positions=positions, inverse=True
            )
        elif _is_npu:
            from sglang.srt.hardware_backend.npu.dsv4.dsv4_rope import Dsv4NpuRoPE

            cos4, sin4 = Dsv4NpuRoPE.for_freqs(self.freqs_cis).get_cos_sin(
                positions,
                o.dtype,
                view_4d=True,
                inverse=True,
                allow_build=True,
                cache_dtype=torch.float32,
            )
            Dsv4NpuRoPE.apply_rotary_mul_inplace(
                o,
                None,
                cos4,
                sin4,
                qk_nope_dim=o.shape[-1] - rd,
            )
        else:
            apply_rotary_emb(o[..., -rd:], self.freqs_cis[positions], inverse=True)

        import os as _eo

        _ep = _eo.environ.get("SGLANG_HPU_DSV41_PROBE")

        def _em(_t, _v):
            if _ep:
                print(
                    "DSV4_OUT %s shape=%r contig=%r"
                    % (_t, tuple(_v.shape), _v.is_contiguous()),
                    flush=True,
                )

        _em("after_rope", o)
        o = o.view(
            o.shape[0],
            self.n_local_groups,
            o.shape[1] * o.shape[2] // self.n_local_groups,
        )
        _em("after_view", o)
        wo_a = self.wo_a.weight.view(self.n_local_groups, self.o_lora_rank, -1)
        if self._use_fast_kernel:
            o = _apply_wo_a_bf16_matmul(
                o,
                wo_a,
                is_decode=forward_batch.forward_mode.is_decode(),
                is_target_verify=forward_batch.forward_mode.is_target_verify(),
                fast_path=self.is_dsv41,
            )
        else:
            o = torch.einsum("bgd,grd->bgr", o.float(), wo_a.float()).to(q.dtype)
        out, _ = self.wo_b(o.reshape(o.shape[0], o.shape[1] * o.shape[2]))
        return out


def _resolve_dspark_pool() -> DeepSeekV4TokenToKVPool:
    pool = get_token_to_kv_pool()
    assert isinstance(pool, DeepSeekV4TokenToKVPool), (
        "DSpark draft attention requires a DeepSeekV4TokenToKVPool, "
        f"got {type(pool).__name__}."
    )
    return pool


class MarkovW2ShardGeometry(msgspec.Struct, frozen=True):
    tp_size: int
    org_vocab_start: int
    org_vocab_end: int
    num_embeddings_per_partition: int
    num_embeddings_padded: int


class DSparkV4MarkovHead(nn.Module):
    markov_head_type = "vanilla"

    def __init__(
        self, *, vocab_size: int, markov_rank: int, is_dsv41: bool = False
    ) -> None:
        super().__init__()
        self.vocab_size = int(vocab_size)
        self.markov_rank = int(markov_rank)
        self._is_dsv41 = bool(is_dsv41)
        if self.markov_rank <= 0:
            raise ValueError(
                f"DSparkV4MarkovHead requires markov_rank > 0, got {self.markov_rank}."
            )
        self.markov_w1 = VocabParallelEmbedding(
            self.vocab_size, self.markov_rank, enable_tp=False
        )
        self._opt_markov_w2_bf16 = envs.SGLANG_DSPARK_OPT_MARKOV_W2_BF16.get()
        self._opt_markov_w2_tp_shard = envs.SGLANG_DSPARK_OPT_MARKOV_W2_TP_SHARD.get()
        markov_w2_dtype = torch.bfloat16 if self._opt_markov_w2_bf16 else torch.float32
        self.markov_w2 = nn.Linear(
            self.markov_rank, self.vocab_size, bias=False, dtype=markov_w2_dtype
        )
        self._tp_shard: Optional[MarkovW2ShardGeometry] = None
        self._shard_group = None

    def configure_tp_shard(self, *, lm_head: nn.Module) -> None:
        if not self._opt_markov_w2_tp_shard:
            return
        if int(lm_head.org_vocab_size) != self.vocab_size:
            raise ValueError(
                "DSpark markov_w2 TP-shard requires lm_head.org_vocab_size == "
                f"markov vocab_size, got {int(lm_head.org_vocab_size)} vs "
                f"{self.vocab_size}."
            )
        tp_size = int(lm_head.tp_size)
        per_partition = int(lm_head.num_embeddings_per_partition)
        num_padded = int(lm_head.num_embeddings_padded)
        if per_partition * tp_size != num_padded:
            raise ValueError(
                "DSpark markov_w2 TP-shard could not align to the lm_head partition: "
                f"num_embeddings_per_partition({per_partition}) * tp_size({tp_size}) != "
                f"num_embeddings_padded({num_padded})."
            )
        # Follow lm_head's group choice; attn_tp_group degenerates to size 1
        # under prefill CP while lm_head still shards over the full TP group.
        parallel = get_parallel()
        shard_group = (
            parallel.attn_tp_group
            if getattr(lm_head, "use_attn_tp_group", False)
            else parallel.tp_group
        )
        shard_group_size = shard_group.world_size
        if shard_group_size != tp_size:
            raise ValueError(
                "DSpark markov_w2 TP-shard needs the per-step all-gather group to "
                f"equal the lm_head shard group, got shard_group_size="
                f"{shard_group_size} vs lm_head tp_size={tp_size}. "
                "Disable SGLANG_DSPARK_OPT_MARKOV_W2_TP_SHARD."
            )
        self._shard_group = shard_group
        self._vocab_gather = make_vocab_gather(
            shard_group,
            local_width=per_partition,
            prefer_nvlink=self._is_dsv41
            and envs.SGLANG_DSPARK_NVLINK_VOCAB_GATHER.get(),
        )
        if shard_group.rank == 0:
            cls_name = type(self._vocab_gather).__name__
            logger.info("DSpark markov_w2 vocab gather: %s", cls_name)
        self._tp_shard = MarkovW2ShardGeometry(
            tp_size=tp_size,
            org_vocab_start=int(lm_head.shard_indices.org_vocab_start_index),
            org_vocab_end=int(lm_head.shard_indices.org_vocab_end_index),
            num_embeddings_per_partition=per_partition,
            num_embeddings_padded=num_padded,
        )

    def get_prev_embeddings(self, token_ids: torch.Tensor) -> torch.Tensor:
        return self.markov_w1(token_ids.long())

    def project_bias(
        self, latent_states: torch.Tensor, *, weight: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        weight = self.markov_w2.weight if weight is None else weight
        if self._opt_markov_w2_bf16:
            return F.linear(latent_states.to(weight.dtype), weight).float()
        return F.linear(latent_states.float(), weight)

    def compute_step_bias(
        self, token_ids: torch.Tensor, hidden_states: Optional[torch.Tensor]
    ) -> torch.Tensor:
        del hidden_states
        return self.project_bias(self.get_prev_embeddings(token_ids))

    def apply_step_logits(
        self,
        logits: torch.Tensor,
        *,
        token_ids: torch.Tensor,
        hidden_states: Optional[torch.Tensor],
    ) -> torch.Tensor:
        if self._tp_shard is not None:
            return self._apply_step_logits_sharded(
                base_local=logits, token_ids=token_ids
            )
        return logits + self.compute_step_bias(token_ids, hidden_states)

    def _apply_step_logits_sharded(
        self, *, base_local: torch.Tensor, token_ids: torch.Tensor
    ) -> torch.Tensor:
        shard = self._tp_shard
        latent = self.get_prev_embeddings(token_ids)
        weight_local = self.markov_w2.weight[
            shard.org_vocab_start : shard.org_vocab_end
        ]
        if self._opt_markov_w2_bf16:
            bias = F.linear(latent.to(weight_local.dtype), weight_local)
        else:
            bias = F.linear(latent.float(), weight_local)
        step_local = BuildStepLocal.execute(bias=bias, base_local=base_local)
        full = self._vocab_gather(step_local)
        return full[..., : self.vocab_size]

    @property
    def supports_sharded_greedy(self) -> bool:
        return (
            self._is_dsv41 and self._tp_shard is not None and self._opt_markov_w2_bf16
        )

    def sample_block_greedy_fused(self, base_logits, *, first_prev_tokens):
        if not self.supports_sharded_greedy or not base_logits.is_cuda:
            return None
        from sglang.kernels.ops.speculative.dspark.sharded_greedy import (
            sharded_greedy_step,
        )

        shard = self._tp_shard
        weight = self.markov_w2.weight[shard.org_vocab_start : shard.org_vocab_end]
        prev = first_prev_tokens.long()
        tokens = []
        for step in range(base_logits.shape[1]):
            latent = self.get_prev_embeddings(prev)
            # Preserve the same BF16 GEMM rounding before the FP32 logits add.
            bias = F.linear(latent.to(weight.dtype), weight)
            prev = sharded_greedy_step(
                bias,
                base_logits[:, step],
                group=self._shard_group,
                vocab_start=shard.org_vocab_start,
                gather=self._vocab_gather.gather_stacked,
            )
            tokens.append(prev)
        return torch.stack(tokens, dim=1)

    def forward(self, token_ids: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        embed = self.get_prev_embeddings(token_ids)
        logits = self.project_bias(embed)
        return logits, embed

    def sample_block(
        self,
        base_logits: torch.Tensor,
        *,
        first_prev_tokens: torch.Tensor,
        hidden_states: Optional[torch.Tensor],
        sampler: StepSampler,
        collect_corrected: bool = True,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        return run_markov_block(
            self,
            base_logits,
            first_prev_tokens=first_prev_tokens,
            hidden_states=hidden_states,
            sampler=sampler,
            collect_corrected=collect_corrected,
        )


def build_dspark_v4_confidence_head(
    *, config: DeepSeekV4Config, markov_rank: int
) -> Optional[DSparkConfidenceHead]:
    if read_ragged_verify_mode() is RaggedVerifyMode.STATIC:
        return None
    if not hasattr(config, "enable_confidence_head"):
        logger.warning(
            "DSpark draft config has no enable_confidence_head field; treating the "
            "confidence head as enabled."
        )
    with_markov_cfg = getattr(config, "confidence_head_with_markov", None)
    with_markov = (
        (markov_rank > 0) if with_markov_cfg is None else bool(with_markov_cfg)
    )
    if with_markov and markov_rank <= 0:
        raise ValueError(
            "DSpark V4 confidence_head_with_markov requires markov_rank > 0, "
            f"got markov_rank={markov_rank}."
        )
    return DSparkConfidenceHead(
        hidden_size=int(config.hidden_size),
        markov_rank=int(markov_rank),
        with_markov=with_markov,
        bias=False,
    )


def _dspark_stage_config(config: DeepSeekV4Config) -> DeepSeekV4Config:
    n_routed = int(getattr(config, "dspark_n_routed_experts", 0) or 0)
    n_active = int(getattr(config, "dspark_num_experts_per_tok", 0) or 0)
    has_vision = int(getattr(config, "vision_n_layers", 0) or 0) > 0
    if not (n_routed or n_active or has_vision):
        return config
    stage_config = copy.copy(config)
    if n_routed:
        stage_config.n_routed_experts = n_routed
    if n_active:
        stage_config.num_experts_per_tok = n_active
    if has_vision:
        stage_config.vision_n_layers = 0
    return stage_config


class DSparkV4Stage(DeepseekV4DecoderLayer):
    def __init__(
        self,
        config: DeepSeekV4Config,
        layer_id: int,
        stage_id: int,
        num_stages: int,
        num_target_layers: int,
        quant_config: Optional[QuantizationConfig] = None,
        prefix: str = "",
        alt_streams: Optional[List[torch.cuda.Stream]] = None,
        hc_stats_stream: Optional[torch.cuda.Stream] = None,
        moe_routed_quant_stream: Optional[torch.cuda.Stream] = None,
    ) -> None:
        super().__init__(
            config=_dspark_stage_config(config),
            layer_id=layer_id,
            quant_config=quant_config,
            prefix=prefix,
            is_nextn=True,
            alt_streams=alt_streams,
            hc_stats_stream=hc_stats_stream,
            moe_routed_quant_stream=moe_routed_quant_stream,
        )
        self.stage_id = stage_id
        self.dim = config.hidden_size

        if stage_id == 0:
            if num_target_layers <= 0:
                raise ValueError(
                    "DSpark needs target layers for the target-hidden projection."
                )
            self.main_proj = ReplicatedLinear(
                config.hidden_size * num_target_layers,
                config.hidden_size,
                bias=False,
                quant_config=quant_config,
                prefix=add_prefix("main_proj", prefix),
            )
            self.main_norm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)

        if stage_id == num_stages - 1:
            self.norm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
            if self.hc_pre_from_prev_sublayer:
                # V4.1 collapses the head with the last FFN's pre-mix; the
                # checkpoint carries no hc_head_* tensors for the stages.
                self.hc_head_fn = self.hc_head_base = self.hc_head_scale = None
            else:
                (
                    self.hc_head_fn,
                    self.hc_head_base,
                    self.hc_head_scale,
                ) = make_hc_head_params(config.hc_mult, config.hidden_size)

    def _build_self_attn(
        self,
        *,
        config: DeepSeekV4Config,
        layer_id: int,
        quant_config: Optional[QuantizationConfig],
        prefix: str,
        alt_streams: Optional[List[torch.cuda.Stream]],
        compress_ratio_override: Optional[int],
    ) -> nn.Module:
        del compress_ratio_override
        return DSparkAttention(
            config=config,
            layer_id=layer_id,
            quant_config=quant_config,
            prefix=prefix,
            alt_streams=alt_streams,
        )

    def _hc_pre_block(
        self,
        x: torch.Tensor,
        hc_fn: torch.Tensor,
        hc_scale: torch.Tensor,
        hc_base: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        y, post, comb, _ = self.hc_pre(x, hc_fn, hc_scale, hc_base)
        return y, post, comb

    def _hc_post_block(
        self,
        x: torch.Tensor,
        residual: torch.Tensor,
        post: torch.Tensor,
        comb: torch.Tensor,
    ) -> torch.Tensor:
        return self.hc_post(x, residual, post, comb)

    def forward(
        self,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
        forward_batch: ForwardBatch,
        prev_pre: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        if self.hc_pre_from_prev_sublayer:
            return self._forward_hc_pre_from_prev(
                positions, hidden_states, forward_batch, prev_pre
            )
        residual = hidden_states
        x, post, comb = self._hc_pre_block(
            hidden_states, self.hc_attn_fn, self.hc_attn_scale, self.hc_attn_base
        )
        x = self.input_layernorm(x)
        with self.self_attn.maybe_use_decode_attn_tp(forward_batch):
            x = self.self_attn(positions, x, forward_batch)
        x = self._hc_post_block(x, residual, post, comb)

        residual = x
        x, post, comb = self._hc_pre_block(
            x, self.hc_ffn_fn, self.hc_ffn_scale, self.hc_ffn_base
        )
        x = self.post_attention_layernorm(x)
        x = self._run_ffn(x, forward_batch)
        x = self._hc_post_block(x, residual, post, comb)
        return x, None

    def _forward_hc_pre_from_prev(
        self,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
        forward_batch: ForwardBatch,
        prev_pre: Optional[torch.Tensor],
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        stats_stream = self._get_hc_stats_stream(hidden_states, forward_batch)
        residual = hidden_states
        x = self._hc_combine(
            hidden_states, prev_pre, self.input_layernorm, stats_stream
        )
        with self.self_attn.maybe_use_decode_attn_tp(forward_batch):
            x = self.self_attn(positions, x, forward_batch)
        attn_pre, attn_post, attn_comb = self._hc_mix_stats(
            hidden_states,
            self.hc_attn_fn,
            self.hc_attn_scale,
            self.hc_attn_base,
            stats_stream,
        )
        if stats_stream is not None:
            torch.cuda.current_stream().wait_stream(stats_stream)
        hidden_states = self.hc_post(x, residual, attn_post, attn_comb)

        residual = hidden_states
        x = self._hc_combine(
            hidden_states, attn_pre, self.post_attention_layernorm, stats_stream
        )
        x = self._run_ffn(x, forward_batch)
        ffn_pre, ffn_post, ffn_comb = self._hc_mix_stats(
            hidden_states,
            self.hc_ffn_fn,
            self.hc_ffn_scale,
            self.hc_ffn_base,
            stats_stream,
        )
        if stats_stream is not None:
            torch.cuda.current_stream().wait_stream(stats_stream)
        hidden_states = self.hc_post(x, residual, ffn_post, ffn_comb)
        return hidden_states, ffn_pre

    def _run_ffn(self, x: torch.Tensor, forward_batch: ForwardBatch) -> torch.Tensor:
        shape = x.shape
        x = x.reshape(-1, self.dim)
        y = self._run_moe_ffn_dp_sync(
            x, forward_batch, input_ids=None, input_ids_global=None
        )
        return y.view(shape)


class DeepseekV4ForCausalLMDSpark(nn.Module):
    # ModelSlim NPU checkpoints carry QuaRot-aligned, MTP-local
    # embedding/head weights. The native CUDA path keeps the original DSpark
    # behavior and shares the target model's vocabulary modules.
    uses_own_vocab_modules = _is_npu

    @classmethod
    def shared_experts_fusion_disable_reason(
        cls,
        hf_config,
        quant_config,
    ):
        if _is_npu:
            return (
                "NPU DSpark ModelSlim weight loading does not support mapping "
                "shared experts into fused expert slots."
            )

        return DeepseekV4ForCausalLM.shared_experts_fusion_disable_reason(
            hf_config, quant_config
        )

    def __init__(
        self,
        config: DeepSeekV4Config,
        quant_config: Optional[QuantizationConfig] = None,
        prefix: str = "",
    ) -> None:
        super().__init__()
        self.config = config
        self.quant_config = quant_config
        self.num_fused_shared_experts = (
            0 if is_shared_experts_fusion_disabled() else config.n_shared_experts
        )

        dspark_config = parse_dspark_draft_config(draft_hf_config=config)
        if not dspark_config.require_markov():
            raise ValueError(
                "DSpark V4 draft requires markov_rank > 0, "
                f"got markov_rank={dspark_config.markov_rank}."
            )
        self.gamma = int(
            dspark_config.resolve_gamma(default=int(config.num_hidden_layers))
        )
        self.sample_from_anchor = get_dspark_sample_from_anchor(config)
        self.block_size = self.gamma
        if dspark_config.target_layer_ids is not None:
            self.num_stages = len(dspark_config.target_layer_ids)
        else:
            self.num_stages = int(getattr(config, "num_nextn_predict_layers", 1) or 1)

        target_num_layers = (
            int(dspark_config.num_target_layers)
            if dspark_config.num_target_layers is not None
            else int(getattr(config, "num_hidden_layers", 1))
        )
        if dspark_config.target_layer_ids is not None:
            self.num_target_features = len(dspark_config.target_layer_ids)
        else:
            self.num_target_features = target_num_layers

        self.start_layer = 0
        self.end_layer = self.num_stages
        use_multi_stream = (
            envs.SGLANG_OPT_USE_MULTI_STREAM_OVERLAP.get()
            and envs.SGLANG_DSPARK_ENABLE_MULTI_STREAM.get()
            and torch.cuda.is_available()
        )
        self.alt_streams: Optional[List[torch.cuda.Stream]] = (
            [torch.cuda.Stream()] if use_multi_stream else None
        )
        self.moe_routed_quant_stream = (
            torch.cuda.Stream()
            if use_multi_stream
            and torch.version.cuda is not None
            and getattr(config, "hc_pre_from_prev_sublayer", False)
            else None
        )
        self.hc_stats_stream = (
            torch.cuda.Stream()
            if use_multi_stream
            and torch.version.cuda is not None
            and get_platform().is_blackwell
            and getattr(config, "hc_pre_from_prev_sublayer", False)
            else None
        )
        self.stages = nn.ModuleList(
            [
                DSparkV4Stage(
                    config=config,
                    layer_id=stage_id,
                    stage_id=stage_id,
                    num_stages=self.num_stages,
                    num_target_layers=self.num_target_features,
                    quant_config=quant_config,
                    prefix=add_prefix(f"stages.{stage_id}", prefix),
                    alt_streams=self.alt_streams,
                    hc_stats_stream=self.hc_stats_stream,
                    moe_routed_quant_stream=self.moe_routed_quant_stream,
                )
                for stage_id in range(self.num_stages)
            ]
        )
        self.markov_head = DSparkV4MarkovHead(
            vocab_size=int(config.vocab_size),
            markov_rank=int(dspark_config.markov_rank),
            is_dsv41=getattr(config, "model_type", None) == "deepseek_v41",
        )
        self.confidence_head = build_dspark_v4_confidence_head(
            config=config, markov_rank=int(dspark_config.markov_rank)
        )
        self.hc_mult = int(config.hc_mult)
        self.norm_eps = float(config.rms_norm_eps)
        self.hc_eps = float(config.hc_eps)
        self.hc_pre_from_prev_sublayer = bool(
            getattr(config, "hc_pre_from_prev_sublayer", False)
        )

        if self.uses_own_vocab_modules:
            self.embed_tokens = VocabParallelEmbedding(
                config.vocab_size,
                config.hidden_size,
                prefix=add_prefix("embed_tokens", prefix),
                enable_tp=not is_dp_attention_enabled(),
            )
            self.lm_head = ParallelLMHead(
                config.vocab_size,
                config.hidden_size,
                prefix=add_prefix("lm_head", prefix),
                use_attn_tp_group=get_parallel().enable_dp_lm_head,
            )
        else:
            self.embed_tokens: Optional[nn.Module] = None
            self.lm_head: Optional[nn.Module] = None
        self._use_fp32_lm_head = envs.SGLANG_DSPARK_FP32_LM_HEAD.get()
        self._opt_markov_w2_tp_shard = envs.SGLANG_DSPARK_OPT_MARKOV_W2_TP_SHARD.get()
        if self.lm_head is not None:
            self.markov_head.configure_tp_shard(lm_head=self.lm_head)

    @property
    def enable_confidence_head(self) -> bool:
        return self.confidence_head is not None

    def attach_shared_modules(
        self, *, embed_tokens: nn.Module, lm_head: nn.Module
    ) -> None:
        if not self.uses_own_vocab_modules:
            self.embed_tokens = embed_tokens
            self.lm_head = lm_head
        self.markov_head.configure_tp_shard(lm_head=self.lm_head)

    def project_target_hidden(self, main_hidden: torch.Tensor) -> torch.Tensor:
        stage0 = self.stages[0]
        import os as _m4

        if _m4.environ.get("SGLANG_HPU_DSV41_PROBE"):
            _w = None
            for _n, _p in stage0.main_proj.named_parameters():
                _w = _p
                break
            print(
                "DSV4_MAT4 main_proj type=%r weight=%r dev=%r contig=%r"
                % (
                    type(stage0.main_proj).__name__,
                    tuple(_w.shape) if _w is not None else None,
                    _w.device if _w is not None else None,
                    _w.is_contiguous() if _w is not None else None,
                ),
                flush=True,
            )
            if _w is not None:
                _w.cpu()
                print("DSV4_MAT4 weight_bound", flush=True)
        projected, _ = stage0.main_proj(main_hidden)
        if _m4.environ.get("SGLANG_HPU_DSV41_PROBE"):
            print("DSV4_MAT4 projected", flush=True)
            projected.cpu()
            print("DSV4_MAT4 projected_bound", flush=True)
        import os as _m5

        if _m5.environ.get("SGLANG_HPU_DSV41_PROBE"):
            _n = stage0.main_norm
            _ws = list(_n.named_parameters()) if hasattr(_n, "named_parameters") else []
            print(
                "DSV4_MAT5 main_norm type=%r params=%r eps=%r"
                % (
                    type(_n).__name__,
                    [(k, tuple(v.shape), str(v.device), v.is_contiguous())
                     for k, v in _ws],
                    getattr(_n, "eps", None),
                ),
                flush=True,
            )
            for _k, _v in _ws:
                _v.cpu()
            print("DSV4_MAT5 norm_weights_bound", flush=True)
        _normed = stage0.main_norm(projected)
        if _m5.environ.get("SGLANG_HPU_DSV41_PROBE"):
            print("DSV4_MAT5 normed", flush=True)
            _normed.cpu()
            print("DSV4_MAT5 normed_bound", flush=True)
        return _normed

    def write_target_hidden_kv(
        self,
        *,
        main_hidden: torch.Tensor,
        swa_loc: torch.Tensor,
        positions: torch.Tensor,
        pool: DeepSeekV4TokenToKVPool,
    ) -> None:
        # A verify window's commit (a few rows, every one inside the ring) runs as one program: the three stages'
        # projection, norm, RoPE, pack and store (the eager loop below was 24-31 ms a round). A prefill's write
        # carries the prompt's rows, of which only the ring's tail is kept: it stays on the eager loop.
        if _is_hpu and int(positions.numel()) <= _COMMIT_PROGRAM_MAX_ROWS:
            from sglang.srt.hardware_backend.hpu.dsv4 import capture as hpu_dsv4_capture

            attentions = [stage.self_attn for stage in self.stages]
            if any(getattr(attn, "_hpu_orchestrator", None) is None or getattr(attn, "_hpu_shared_state", None) is None
                   for attn in attentions):
                raise RuntimeError("DSpark commit on HPU: every draft stage's Gaudi attention must be bound before the KV write")
            if int(positions.numel()) > min(int(attn._hpu_orchestrator.swa.shape[0]) for attn in attentions):
                raise RuntimeError("DSpark commit on HPU: the verify window has more rows than the draft's SWA ring")
            tables = [
                attn._hpu_shared_state.rotary_bucket("swa_rotary", attn._hpu_orchestrator._rotary_length())
                for attn in attentions
            ]
            hpu_dsv4_capture.compiled_commit_kv(self)(main_hidden, positions, *tables)
            # The ring write must land before the next round's draft reads it: without this the device timed out
            # ("Compute or dma timeout") within the first rounds, 3 of 3 boots; with a barrier here, none of 2.
            torch.hpu.synchronize()
            return
        import os as _m3

        if _m3.environ.get("SGLANG_HPU_DSV41_PROBE"):
            print(
                "DSV4_MAT3 main_hidden shape=%r contig=%r"
                % (tuple(main_hidden.shape), main_hidden.is_contiguous()),
                flush=True,
            )
            main_hidden.cpu()
            print("DSV4_MAT3 main_hidden_bound", flush=True)
        main_x = self.project_target_hidden(main_hidden)
        if _m3.environ.get("SGLANG_HPU_DSV41_PROBE"):
            print("DSV4_MAT3 main_x", flush=True)
            main_x.cpu()
            print("DSV4_MAT3 main_x_bound", flush=True)
        swa_loc = swa_loc.to(torch.int32)
        import os as _m6

        if _m6.environ.get("SGLANG_HPU_DSV41_PROBE"):
            print(
                "DSV4_MAT6 main_x shape=%r contig=%r dev=%r"
                % (tuple(main_x.shape), main_x.is_contiguous(), main_x.device),
                flush=True,
            )
            main_x.cpu()
            print("DSV4_MAT6 main_x_bound", flush=True)
            for _i, _st in enumerate(self.stages):
                _wkv = _st.self_attn.wkv
                _ps = list(_wkv.named_parameters())
                print(
                    "DSV4_MAT6 wkv[%d] type=%r params=%r"
                    % (
                        _i, type(_wkv).__name__,
                        [(k, tuple(v.shape), str(v.device), v.is_contiguous())
                         for k, v in _ps],
                    ),
                    flush=True,
                )
                for _k, _v in _ps:
                    _v.cpu()
                print("DSV4_MAT6 wkv[%d]_bound" % _i, flush=True)
        kvs = CommitKvProj.execute(
            main_x=main_x,
            wkv_linears=[stage.self_attn.wkv for stage in self.stages],
            # The FlashMLA writer reads an explicit KV row stride, so views are fine.
            allow_strided_output=(
                get_platform().is_blackwell
                and not is_unified_kv_triton()
                and not pool.uniform_fp8
            ),
        )
        if _m6.environ.get("SGLANG_HPU_DSV41_PROBE"):
            print("DSV4_MAT6 kvs n=%d" % len(kvs), flush=True)
        # Under unified_kv the swa_kv_pool is None; the caller passes a unified
        # ring loc (state_slot * ring + pos % ring, -1 for uncommitted) so the
        # store just needs to target the bf16 ring instead of the fp8 flashmla
        # buffer. Same swa_loc/positions contract either way.
        store_kv = (
            pool.set_unified_key_buffer_radix_fused_norm_rope
            if is_unified_kv_triton()
            else pool.set_swa_key_buffer_radix_fused_norm_rope
        )
        for stage, kv in zip(self.stages, kvs):
            attn = stage.self_attn
            orch = getattr(attn, "_hpu_orchestrator", None)
            shared = getattr(attn, "_hpu_shared_state", None)
            if orch is not None and shared is not None:
                # HPU: the fused norm+rope store has no implementation here - both
                # of its branches are triton/FlashMLA kernels - and freqs_cis is
                # None by design on this platform, because Gaudi has no complex
                # dtype.  So do what the target's HPU attention does: norm, RoPE
                # against the real-valued table, then the rope-free writer into the
                # orchestrator's own cache.  (STEP_LATENCY_NOTES.md 6.184-6.201.)
                from sglang.srt.hardware_backend.hpu.dsv4.math import (
                    _pack_swa_torch,
                    apply_rope,
                    rms_norm,
                )

                import os as _m2

                _p2 = _m2.environ.get("SGLANG_HPU_DSV41_PROBE")
                if _p2:
                    print("DSV4_MAT2 kv", flush=True)
                    kv.cpu()
                    _kn = getattr(attn, "kv_norm", None)
                    _kw = getattr(_kn, "weight", None) if _kn is not None else None
                    print(
                        "DSV4_MAT7 kv_norm type=%r weight=%r dev=%r contig=%r "
                        "eps=%r has_kv_norm=%r"
                        % (
                            type(_kn).__name__ if _kn is not None else None,
                            tuple(_kw.shape) if _kw is not None else None,
                            str(_kw.device) if _kw is not None else None,
                            _kw.is_contiguous() if _kw is not None else None,
                            getattr(attn, "eps", None),
                            hasattr(attn, "kv_norm"),
                        ),
                        flush=True,
                    )
                    if _kw is not None:
                        _kw.data.cpu()
                        print("DSV4_MAT7 kv_norm_weight_bound", flush=True)
                k = rms_norm(kv, attn.kv_norm.weight.data, attn.eps)
                if _p2:
                    print("DSV4_MAT2 norm", flush=True)
                    k.cpu()
                # The length comes from the orchestrator: its bucket already covers
                # every rotated position, so nothing is read back from the device.
                k = apply_rope(
                    k,
                    positions,
                    shared.rotary_bucket("swa_rotary", orch._rotary_length()),
                )
                ring_rows = int(orch.swa.shape[0])
                tail = min(int(positions.numel()), ring_rows)
                if tail > 0:
                    # .contiguous(), because the validator rejects a strided view
                    # whose base never materialised - "Strided Params Has Value: 1"
                    # - and these slices are exactly that (6.193-6.201).
                    tail_positions = (
                        positions if tail == int(positions.numel())
                        else positions[-tail:]
                    )
                    tail_positions = tail_positions.remainder(ring_rows).long().contiguous()
                    tail_k = (
                        k if tail == int(k.shape[0]) else k[-tail:]
                    ).contiguous()
                    import os as _po

                    if _po.environ.get("SGLANG_HPU_DSV41_PROBE"):
                        # Bisect: pack into a fresh buffer of the same shape first.
                        # If this succeeds and the orch.swa write below fails, the
                        # rejection follows the buffer; if this fails, it follows
                        # pack_swa or the index.
                        _probe = torch.zeros_like(orch.swa)
                        _probe.index_copy_(
                            0, tail_positions, _pack_swa_torch(tail_k)
                        )
                        print("DSV4_PROBE fresh_buffer_ok", flush=True)
                    import os as _mo

                    if _mo.environ.get("SGLANG_HPU_DSV41_PROBE"):
                        # Force each operand to materialise, in order, so the last
                        # marker printed before the failure names the unbound one
                        # (STEP_LATENCY_NOTES.md 6.210).
                        print("DSV4_MAT swa", flush=True)
                        orch.swa.cpu()
                        print("DSV4_MAT pos", flush=True)
                        tail_positions.cpu()
                        print("DSV4_MAT packed", flush=True)
                        _pack_swa_torch(tail_k).cpu()
                        print("DSV4_MAT all_bound", flush=True)
                    # _pack_swa_torch, not pack_swa: the latter prefers the native
                    # custom_deepseek_v41_swa_pack_bf16_gaudi2 op on HPU, whose
                    # result does not materialise here, while this pure-torch
                    # implementation is what every other device uses
                    # (STEP_LATENCY_NOTES.md 6.221).
                    orch.swa.index_copy_(
                        0, tail_positions, _pack_swa_torch(tail_k)
                    )
                    print("DSV4_PROBE orch_swa_ok", flush=True)
                continue
            store_kv(
                layer_id=attn.layer_id,
                swa_loc=swa_loc,
                kv=kv,
                kv_weight=attn.kv_norm.weight.data,
                eps=attn.eps,
                freqs_cis=attn.freqs_cis,
                positions=positions,
            )

    def forward_embed(self, input_ids: torch.Tensor) -> torch.Tensor:
        if self.embed_tokens is None:
            raise ValueError(
                "DeepseekV4ForCausalLMDSpark requires the target embed_tokens "
                "(call attach_shared_modules first)."
            )
        x = self.embed_tokens(input_ids)
        x = x.unsqueeze(1).repeat(1, self.hc_mult, 1)
        return x

    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        forward_batch: ForwardBatch,
        input_embeds: Optional[torch.Tensor] = None,
        get_embedding: bool = False,
        pp_proxy_tensors=None,
    ) -> LogitsProcessorOutput:
        del get_embedding, pp_proxy_tensors
        if input_embeds is None:
            input_embeds = self.forward_embed(input_ids)
        x = input_embeds
        if _is_hpu:
            from sglang.srt.hardware_backend.hpu.dsv4 import capture as hpu_dsv4_capture

            x, pre = hpu_dsv4_capture.compiled_draft_stages(self)(positions, x, forward_batch)
        else:
            pre = None
            for stage in self.stages:
                x, pre = stage(positions, x, forward_batch, pre)
        if self.hc_pre_from_prev_sublayer:
            from sglang.kernels.ops.layernorm.mhc import hc_combine

            x = hc_combine(x.flatten(1).float(), pre, self.hc_mult, x.dtype)

        return LogitsProcessorOutput(next_token_logits=None, hidden_states=x)

    def collapse_hc_head(self, x: torch.Tensor) -> torch.Tensor:
        if self.hc_pre_from_prev_sublayer:
            assert x.dim() == 2, "V4.1 draft hidden states leave forward() collapsed"
            return x
        last = self.stages[-1]
        return hc_head_torch(
            x,
            last.hc_head_fn,
            last.hc_head_scale,
            last.hc_head_base,
            norm_eps=self.norm_eps,
            hc_eps=self.hc_eps,
        )

    def compute_base_logits(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        x_post_hc = self.collapse_hc_head(x)
        return self._logits_from_x_post_hc(x_post_hc), x_post_hc

    def _logits_from_x_post_hc(self, x_post_hc: torch.Tensor) -> torch.Tensor:
        if self.lm_head is None:
            raise ValueError(
                "DeepseekV4ForCausalLMDSpark requires the target lm_head "
                "(call attach_shared_modules first)."
            )
        last = self.stages[-1]
        x = last.norm(x_post_hc)
        weight = self.lm_head.weight
        if self._use_fp32_lm_head and weight.is_floating_point():
            local_logits = F.linear(x.float(), weight.float())
        else:
            local_logits = project_through_lm_head(x, self.lm_head)
        if self._opt_markov_w2_tp_shard:
            return local_logits
        return gather_and_crop_vocab(local_logits, self.lm_head)

    def compute_confidence(
        self,
        *,
        anchor_tokens: torch.Tensor,
        sampled_tokens: torch.Tensor,
        x_post_hc: torch.Tensor,
    ) -> Optional[torch.Tensor]:
        confidence_head = self.confidence_head
        if confidence_head is None:
            return None
        bs = int(anchor_tokens.shape[0])
        x_post_hc = x_post_hc.view(bs, self.gamma, -1)
        if confidence_head.with_markov:
            prev_seq = torch.cat(
                [anchor_tokens.view(-1, 1), sampled_tokens[:, : self.gamma - 1]], dim=1
            )
            markov_embed_stack = self.markov_head.get_prev_embeddings(prev_seq)
        else:
            markov_embed_stack = None
        confidence_raw = confidence_head(x_post_hc, markov_embed_stack)
        confidence = confidence_head.apply_sts(confidence_raw)
        expect(_CONFIDENCE, confidence)
        return confidence

    def load_weights(self, weights: Iterable[Tuple[str, torch.Tensor]]) -> None:
        params_dict = dict(self.named_parameters())
        loaded_params = set()

        weights = _dequant_fp8_wo_a_streaming(weights)

        stacked_params_mapping = DEEPSEEK_V4_STACKED_PARAMS_MAPPING
        from sglang.srt.layers.moe.fused_moe_triton import FusedMoE

        expert_params_mapping = FusedMoE.make_expert_params_mapping(
            ckpt_gate_proj_name="gate_proj",
            ckpt_down_proj_name="down_proj",
            ckpt_up_proj_name="up_proj",
            num_experts=(self.config.n_routed_experts + self.num_fused_shared_experts),
        )

        for name, loaded_weight in weights:
            mapped = (
                self._remap_dspark_weight_name_npu(name)
                if _is_npu
                else self._remap_dspark_weight_name(name)
            )
            if mapped is None:
                continue
            if self.num_fused_shared_experts > 0 and ".mlp.shared_experts." in mapped:
                mapped = mapped.replace(
                    ".mlp.shared_experts.",
                    f".mlp.experts.{self.config.n_routed_experts}.",
                )
            for param_name, weight_name, shard_id in stacked_params_mapping:
                if weight_name not in mapped:
                    continue
                candidate = mapped.replace(weight_name, param_name)
                if candidate not in params_dict:
                    continue
                param = params_dict[candidate]
                weight_loader = param.weight_loader
                weight_loader(param, loaded_weight, shard_id)
                loaded_params.add(candidate)
                break
            else:
                for (
                    param_name,
                    weight_name,
                    expert_id,
                    shard_id,
                ) in expert_params_mapping:
                    if weight_name not in mapped:
                        continue
                    candidate = mapped.replace(weight_name, param_name)
                    if candidate not in params_dict:
                        continue
                    param = params_dict[candidate]
                    weight_loader = param.weight_loader
                    weight_loader(
                        param,
                        loaded_weight,
                        candidate,
                        shard_id=shard_id,
                        expert_id=expert_id,
                    )
                    loaded_params.add(candidate)
                    break
                else:
                    if mapped not in params_dict:
                        logger.warning(
                            "DSpark V4 draft: unexpected weight %r -> %r", name, mapped
                        )
                        continue
                    param = params_dict[mapped]
                    weight_loader = getattr(
                        param, "weight_loader", default_weight_loader
                    )
                    weight_loader(param, loaded_weight)
                    loaded_params.add(mapped)

        self._assert_confidence_head_loaded(
            params_dict=params_dict, loaded_params=loaded_params
        )

    def _assert_confidence_head_loaded(
        self, *, params_dict: dict, loaded_params: set
    ) -> None:
        if self.confidence_head is None:
            return
        confidence_param_names = {
            name for name in params_dict if name.startswith("confidence_head.")
        }
        missing = confidence_param_names - loaded_params
        if missing:
            raise ValueError(
                f"DSpark V4 confidence head is enabled but the checkpoint is missing "
                f"{sorted(missing)}. Provide a checkpoint with trained confidence weights, "
                f"or disable the confidence head (enable_confidence_head=False)."
            )

    def _remap_dspark_weight_name(self, name: str) -> Optional[str]:
        if name.startswith(("embed.", "embed_tokens.", "head.", "lm_head.")):
            return None
        if "rotary_emb.inv_freq" in name:
            return None

        if not name.startswith("mtp."):
            return None
        parts = name.split(".", 2)
        if len(parts) < 3:
            return None
        stage_id, rest = parts[1], parts[2]

        if rest.startswith("markov_head."):
            rest = rest.replace("markov_head.embed.", "markov_head.markov_w1.", 1)
            rest = rest.replace("markov_head.head.", "markov_head.markov_w2.", 1)
            return f"markov_head.{rest[len('markov_head.') :]}"

        if rest.startswith("confidence_head."):
            if self.confidence_head is None:
                return None
            return f"confidence_head.{rest[len('confidence_head.') :]}"

        mapped_rest = rest
        mapped_rest = mapped_rest.replace("attn.", "self_attn.", 1)
        mapped_rest = mapped_rest.replace("ffn.", "mlp.", 1)
        mapped_rest = mapped_rest.replace("attn_norm.", "input_layernorm.", 1)
        mapped_rest = mapped_rest.replace("ffn_norm.", "post_attention_layernorm.", 1)
        mapped_rest = mapped_rest.replace(".w1.", ".gate_proj.")
        mapped_rest = mapped_rest.replace(".w2.", ".down_proj.")
        mapped_rest = mapped_rest.replace(".w3.", ".up_proj.")
        mapped_rest = mapped_rest.replace(".gate.tid2eid", ".topk.tid2eid")
        if mapped_rest.endswith(".gate.bias_vl"):
            return None
        mapped_rest = mapped_rest.replace(".gate.bias", ".gate.e_score_correction_bias")
        mapped_rest = mapped_rest.replace(".scale", ".weight_scale_inv")
        return f"stages.{stage_id}.{mapped_rest}"

    def _remap_dspark_weight_name_npu(self, name: str) -> Optional[str]:
        if name.startswith(("embed.", "embed_tokens.", "head.", "lm_head.")):
            return None
        if "rotary_emb.inv_freq" in name:
            return None

        if not name.startswith("mtp."):
            return None
        parts = name.split(".", 2)
        if len(parts) < 3:
            return None
        stage_id, rest = parts[1], parts[2]
        if not stage_id.isdigit():
            return None
        stage_idx = int(stage_id)
        if rest in ("embed.weight", "embed_tokens.weight"):
            return (
                "embed_tokens.weight"
                if self.uses_own_vocab_modules and stage_idx == 0
                else None
            )
        if rest in ("head.weight", "lm_head.weight"):
            return (
                "lm_head.weight"
                if self.uses_own_vocab_modules and stage_idx == self.num_stages - 1
                else None
            )
        if rest.startswith(("embed.", "embed_tokens.", "head.", "lm_head.")):
            return None

        if rest.startswith("markov_head."):
            return f"markov_head.{rest[len('markov_head.') :]}"

        if rest.startswith("confidence_head."):
            if self.confidence_head is None:
                return None
            return f"confidence_head.{rest[len('confidence_head.') :]}"

        mapped_rest = rest
        if mapped_rest.startswith("attn."):
            mapped_rest = "self_attn." + mapped_rest.removeprefix("attn.")
        elif mapped_rest.startswith("ffn."):
            mapped_rest = "mlp." + mapped_rest.removeprefix("ffn.")
        elif mapped_rest.startswith("attn_norm."):
            mapped_rest = "input_layernorm." + mapped_rest.removeprefix("attn_norm.")
        elif mapped_rest.startswith("ffn_norm."):
            mapped_rest = "post_attention_layernorm." + mapped_rest.removeprefix(
                "ffn_norm."
            )
        mapped_rest = mapped_rest.replace(".w1.", ".gate_proj.")
        mapped_rest = mapped_rest.replace(".w2.", ".down_proj.")
        mapped_rest = mapped_rest.replace(".w3.", ".up_proj.")
        mapped_rest = mapped_rest.replace(".gate.tid2eid", ".topk.tid2eid")
        mapped_rest = mapped_rest.replace(".gate.bias", ".gate.e_score_correction_bias")
        if mapped_rest.endswith(".scale"):
            mapped_rest = mapped_rest.removesuffix(".scale") + ".weight_scale_inv"
        return f"stages.{stage_id}.{mapped_rest}"


EntryClass = [DeepseekV4ForCausalLMDSpark]
