from __future__ import annotations
import os

import logging
from typing import TYPE_CHECKING, Any

from sglang.srt.arg_groups.overrides import (
    _deepseek_v4_kv_cache_dtype,
    declare_resolution,
    model_config_of,
    resolving_view,
    run_post_process_pass,
)
from sglang.srt.environ import envs
from sglang.srt.runtime_context import get_platform
from sglang.srt.utils.common import is_npu

if TYPE_CHECKING:
    from sglang.srt.server_args import ServerArgs

logger = logging.getLogger(__name__)


def apply_deepseek_v4_defaults(server_args: ServerArgs, model_arch: str) -> None:
    """Apply DeepSeek V4 environment defaults, request limits, and validation."""
    cfg = resolving_view(server_args)

    # FlashMLA sparse prefill (SGLANG_OPT_FLASHMLA_SPARSE_PREFILL, default on)
    # currently returns incorrect output for DeepSeek-V4-Flash on ROCm/HIP
    # (MI355X), which breaks the disaggregation nightly. Keep the previous
    # (dense prefill) behavior on ROCm until the sparse kernel is validated
    # there;
    if get_platform().is_hip:
        logger.warning(
            "Disabling SGLANG_OPT_FLASHMLA_SPARSE_PREFILL by default on ROCm/HIP "
            f"for {model_arch}; set it explicitly to override."
        )
        envs.SGLANG_OPT_FLASHMLA_SPARSE_PREFILL.set(False)

    # The kv-cache dtype default moved to the resolution pipeline
    # (arg_groups/overrides.py: _deepseek_v4_kv_cache_dtype), invoked here at
    # its legacy slot.

    run_post_process_pass(server_args, _deepseek_v4_kv_cache_dtype)

    if cfg.dsv4_attn_backend == "trtllm":
        from sglang.srt.utils.common import is_sm100_supported

        assert cfg.device == "cuda" and is_sm100_supported(), (
            "--dsv4-attn-backend trtllm requires an SM100/SM103 (Blackwell) GPU."
        )
        # The resolution pipeline materializes "auto" as fp8_e4m3 on CUDA.
        assert cfg.kv_cache_dtype in ("auto", "fp8_e4m3"), (
            "--dsv4-attn-backend trtllm requires kv_cache_dtype=fp8_e4m3, "
            f"got {cfg.kv_cache_dtype}."
        )
        assert not cfg.enable_hisparse, (
            "--dsv4-attn-backend trtllm does not support enable_hisparse."
        )
        assert not (
            cfg.attn_cp_size > 1 or cfg.dcp_size > 1 or cfg.enable_prefill_cp
        ), (
            "--dsv4-attn-backend trtllm does not support context parallelism "
            "(prefill CP, attention CP, or decode CP)."
        )
        # The trtllm backend stores KV in a 512-byte uniform-FP8 layout while
        # FlashMLA uses the 584-byte packed layout; the PD handshake only
        # compares kv_cache_dtype, so mismatched prefill/decode backends would
        # pass the check and transfer garbage. Reject until the handshake
        # carries a layout identifier and the path is tested (#37838).
        assert cfg.disaggregation_mode == "null", (
            "--dsv4-attn-backend trtllm does not support PD disaggregation yet "
            "(uniform-FP8 KV layout is not part of the PD handshake; see "
            "https://github.com/sgl-project/sglang/issues/37838)."
        )
        # The trtllm-gen semaphore buffer is sized from the prefill chunk
        # bound; with chunking disabled a single long request has no bound.
        assert cfg.chunked_prefill_size is not None and cfg.chunked_prefill_size > 0, (
            "--dsv4-attn-backend trtllm requires chunked prefill "
            "(--chunked-prefill-size > 0)."
        )
        logger.info(
            "DeepSeek V4 attention: trtllm backend enabled "
            "(uniform-FP8 KV pool, decode + sparse prefill)."
        )

    if cfg.max_running_requests is None:
        declare_resolution(
            server_args,
            "apply_deepseek_v4_defaults",
            max_running_requests=256,
        )
        logger.warning(
            f"Setting max_running_requests to {cfg.max_running_requests} for {model_arch}."
        )

    if cfg.speculative_algorithm is not None:
        # Case-insensitive: the CLI accepts the algorithm names in any case (and `SpeculativeAlgorithm.from_string` is
        # case-insensitive), but this comparison was against upper-case literals, so `--speculative-algorithm dspark` was
        # rejected with "Only EAGLE and DSPARK ... are supported" while naming the algorithm it had just been given
        # (SERVING_PERFORMANCE.md 647).
        assert str(cfg.speculative_algorithm).upper() in (
            "EAGLE",
            "DSPARK",
        ), (
            f"Only EAGLE and DSPARK speculative algorithms are supported for {model_arch}"
        )
        if cfg.speculative_algorithm == "EAGLE":
            assert cfg.speculative_eagle_topk == 1, (
                f"Only EAGLE speculative algorithm with topk == 1 is supported for {model_arch}"
            )


def validate_deepseek_v4_cp(server_args: ServerArgs) -> None:
    """Validate DeepSeek V4 context-parallel configuration."""
    cfg = resolving_view(server_args)
    if not cfg.enable_prefill_cp:
        return

    if cfg.cp_strategy not in ("interleave", "zigzag"):
        raise ValueError(
            f"DeepSeekV4 only supports interleave/zigzag CP strategy, got {cfg.cp_strategy}"
        )

    if cfg.cp_strategy == "zigzag" and not is_npu():
        raise ValueError(
            "DeepSeekV4 zigzag CP requires the NPU backend; the CUDA backend "
            "reindexes with interleave order."
        )

    declare_resolution(
        server_args,
        "validate_deepseek_v4_cp",
        enable_dp_attention=True,
    )
    declare_resolution(
        server_args,
        "validate_deepseek_v4_cp",
        moe_dense_tp_size=1,
    )
    declare_resolution(
        server_args,
        "validate_deepseek_v4_cp",
        attn_cp_size=cfg.tp_size // cfg.dp_size,
    )
    if not is_npu():
        assert cfg.dp_size == 1, (
            "For round-robin split mode, dp attention is not supported."
        )
        assert cfg.tp_size <= 8, (
            "Context parallel only supports single machine (tp_size <= 8). Cross-machine CP has precision issues."
        )
    supported_a2a_backends = ("none", "deepep", "megamoe", "mori")
    if cfg.moe_a2a_backend not in supported_a2a_backends:
        raise ValueError(
            f"DeepSeekV4 CP supports moe_a2a_backend in {supported_a2a_backends}, "
            f"got {cfg.moe_a2a_backend!r}."
        )
    if model_config_of(server_args).hf_config.model_type != "deepseek_v41":
        # The CP-aware sparse prefill chunk cache is validated on V4.1 only.
        logger.warning(
            "Disabling SGLANG_OPT_FLASHMLA_SPARSE_PREFILL because DeepSeekV4 "
            "context parallelism is enabled."
        )
        envs.SGLANG_OPT_FLASHMLA_SPARSE_PREFILL.set(False)
    logger.warning(
        f"Enable Context Parallel for DeepSeekV4, "
        f"strategy={cfg.cp_strategy}, "
        f"dp_size={cfg.dp_size}, moe_dense_tp_size={cfg.moe_dense_tp_size}, "
        f"attn_cp_size={cfg.attn_cp_size}, ep_size={cfg.ep_size}, tp_size={cfg.tp_size}"
    )


def refuse_decode_pull_with_hierarchical_cache(cfg: Any) -> None:
    """The decode pull defers one request's decode result; with the hierarchical cache's per-step scheduling a
    prompt arriving beside that request is merged into the running batch before the result is taken, and the
    PP stages diverge (SERVING_PERFORMANCE.md 470).  Until the ordering is fixed the pair is refused."""
    from sglang.srt.environ import envs

    if cfg.enable_hierarchical_cache and envs.SGLANG_HPU_PP_DECODE_PULL.get() and cfg.pp_size > 1:
        raise ValueError(
            "--enable-hierarchical-cache with SGLANG_HPU_PP_DECODE_PULL=1 on a PP server is not supported "
            "(SERVING_PERFORMANCE.md 470); unset the pull for a server with the host tier"
        )


def require_single_request_cap(cfg: Any, server_args: ServerArgs) -> None:
    """Refuse a request cap the C1 DeepSeek-V4.1 Gaudi port cannot honour.

    Outside a PD decode instance the port serves one request at a time: the prefill and decode paths assume a
    single contiguous prompt and the CSA2 state is one ring keyed by absolute
    position, so a scheduler step that carries two requests is answered
    *wrongly* rather than refused (``hardware_backend/hpu/dsv4/ARCHIVE.md``
    section 2).  Nothing downstream checks the batch size, and the conservative
    default is the dangerous one - an unset ``--max-running-requests`` is
    resolved to 256 by ``apply_deepseek_v4_defaults`` above - so the cap is
    enforced here, where the resolved value is visible, rather than left to the
    launcher's argument text.
    """
    from sglang.srt.hardware_backend.hpu.dsv4.geometry import NATIVE_WORK_TOKENS

    # Up to NATIVE_WORK_TOKENS requests decode together, each row of the step over its own slot of the state
    # (``dsv4_backend._maybe_enable_slots``, SERVING_PERFORMANCE.md 457, 467).  An extend carries one request: a
    # multi-request extend's segment layout would be baked into the compiled prefill program at trace time (the
    # mechanism of 467), and three prompts sent at once hung a device (468).  Short prompts get their turn between a
    # long prompt's chunks instead (``Scheduler._hpu_park_chunked_req``).
    # The cap is a card's step; under DP attention the scheduler divides --max-running-requests among the cards.
    cap = NATIVE_WORK_TOKENS * (cfg.dp_size if cfg.enable_dp_attention else 1)
    if cfg.max_running_requests is None or cfg.max_running_requests > cap:
        raise ValueError(
            f"DeepSeek-V4.1 Gaudi serves at most {cap} request(s) at a time in this mode "
            f"(disaggregation mode {cfg.disaggregation_mode!r}); pass --max-running-requests <= {cap} "
            f"(got {cfg.max_running_requests!r})."
        )
    if cfg.prefill_max_requests not in (None, 1):
        raise ValueError(
            "DeepSeek-V4.1 Gaudi extends one request at a time; "
            f"--prefill-max-requests must be 1 (got {cfg.prefill_max_requests!r})."
        )
    if cfg.prefill_max_requests is None:
        declare_resolution(server_args, "require_single_request_cap", prefill_max_requests=1)
    if cfg.enable_mixed_chunk:
        raise ValueError("DeepSeek-V4.1 Gaudi does not run mixed extend/decode batches (--enable-mixed-chunk).")


def require_supported_expert_parallel(cfg: Any, ep_size: int = 8) -> None:
    """Refuse an expert-parallel layout the C1 DeepSeek-V4.1 Gaudi port has not run.

    The served contract shards the 384 routed experts EP8 across the eight
    Gaudi2 cards - 48 experts per rank with ``moe_tp_size`` 1 - and only that
    split, with ``--moe-a2a-backend none``, is verified on silicon
    (``hardware_backend/hpu/dsv4/ARCHIVE.md``, "Verified on silicon").
    The other pad-free split, ``--ep-size 4``, is untested
    (``ARCHIVE.md`` explicit-unknowns 6), ``--ep-size 2`` still pads the
    experts, and the all-to-all backends have no Gaudi dispatcher.  ``ep_size``
    is not validated anywhere downstream, so an unqualified layout is served
    rather than refused; it is rejected here, next to the topology check, where
    the resolved value is visible.
    """
    # 1Cat's arrangement splits each expert's intermediate width across TP and keeps all 384 experts on every rank,
    # which is ep_size 1 with the prepared shard loaded as-is (SERVING_PERFORMANCE.md 313 A).  It is opt-in because the
    # prepared-form parameters double the resident expert bytes.
    import os

    if (
        os.environ.get("SGLANG_HPU_DSV41_EXPERT_TP_SPLIT", "0") == "1"
        and cfg.ep_size == 1
        and cfg.moe_a2a_backend == "none"
    ):
        return
    if cfg.ep_size != ep_size or cfg.moe_a2a_backend != "none":
        raise ValueError(
            f"DeepSeek-V4.1 Gaudi TP8 serves the routed experts split EP{ep_size} "
            f"with --moe-a2a-backend none ({384 // ep_size} experts per rank); "
            f"pass --ep-size {ep_size} and --moe-a2a-backend none. Other layouts "
            "are unqualified: --ep-size 4 is untested, --ep-size 2 still pads "
            "the experts, and the all-to-all backends have no Gaudi dispatcher "
            f"(got ep_size={cfg.ep_size!r}, "
            f"moe_a2a_backend={cfg.moe_a2a_backend!r})."
        )


def validate_deepseek_v41_features(server_args: ServerArgs) -> None:
    from sglang.kernels.ops.attention.dsv4.unified_kv_kernels.env_gate import (
        is_unified_kv_triton,
    )

    cfg = resolving_view(server_args)
    if model_config_of(server_args).hf_config.model_type != "deepseek_v41":
        if cfg.enable_encoder_swa_bounded_replay:
            raise ValueError(
                "--enable-encoder-swa-bounded-replay requires DeepSeek-V4.1"
            )
        return

    if get_platform().is_hpu:
        from sglang.srt.hardware_backend.hpu.config import (
            GAUDI_V41_CONTRACT,
            GAUDI_V41_SUPPORTED_TP_SIZES,
            require_visible_devices,
        )

        contract = GAUDI_V41_CONTRACT
        # The contract says "eight cards"; this checks the host agrees before the
        # weights are touched.  An inherited HABANA_VISIBLE_MODULES=0,1,2,3 makes
        # torch.hpu see four, and without this the topology check below would
        # happily pass a TP8 configuration against a four-device world.
        # Plain TP, no context parallelism and no data parallelism.  TP8 across all
        # eight cards is the arrangement this work was measured on; TP4 is also
        # accepted because the prepared-weight path was scoped for four cards.
        #
        # TP2 x PP2 - four cards, two pipeline stages - is what 1Cat actually runs,
        # and an earlier revision of this comment said TP4 was, which was wrong.
        # sglang does support pipeline parallelism (``arg_groups/fields/parallel.py``
        # declares ``pp_size`` with ``--pipeline-parallel-size``); this port refused
        # it because of that misidentification.  Both relaxations stay behind
        # ``SGLANG_HPU_DSV41_EXPERIMENTAL_TOPOLOGY`` because the raw checkpoint is
        # 124.5 GB per card over four cards against 96 GB available, so the topology
        # is expressible but not yet loadable until the prepared weights are used.
        # The served layout is DP-X: one card a process (tp 1), no pipeline stages, 1..8 independent replicas.  The
        # sharded layouts this hook used to accept - TP4, TP8, TP2 x PP2 - are archived with the rest of that path
        # (devtools/hpu/archived/README.md), and so is the flag that used to re-enable them, so the refusal is now the
        # same sentence the launcher gives rather than a second, older contract.
        from sglang.srt.hardware_backend.hpu.config import GAUDI_V41_MAX_DP_SIZE

        # DP attention with the experts split across the same cards is still one card's attention a process (attention TP
        # = tp / dp = 1); only the routed experts are sharded, a window a card (SERVING_PERFORMANCE.md 6).
        experts_split = cfg.enable_dp_attention and cfg.tp_size == cfg.dp_size == cfg.ep_size
        if cfg.tp_size != 1 and not experts_split:
            raise ValueError(
                f"DeepSeek-V4.1 Gaudi serves one card's attention a process: --tp-size must be 1 (got {cfg.tp_size!r}), "
                "or equal to --dp-size and --ep-size with --enable-dp-attention.  TP4, TP8 and TP2 x PP2 are archived "
                "(devtools/hpu/archived/README.md)."
            )
        if cfg.pp_size != 1:
            raise ValueError(
                f"DeepSeek-V4.1 Gaudi has no pipeline stages: --pp-size must be 1 (got {cfg.pp_size!r}).  "
                "The TP2 x PP2 path is archived; the replicas that replace it are --dp-size 1..8."
            )
        if not 1 <= cfg.dp_size <= GAUDI_V41_MAX_DP_SIZE:
            raise ValueError(
                f"DeepSeek-V4.1 Gaudi runs 1..{GAUDI_V41_MAX_DP_SIZE} data-parallel replicas, one a card "
                f"(got --dp-size {cfg.dp_size!r})."
            )
        # The cards the run needs: the replicas times the tensor-parallel width, except under DP attention, where sglang counts
        # the data-parallel ranks inside --tp-size.
        require_visible_devices(cfg.tp_size if experts_split else cfg.dp_size * cfg.tp_size)
        if cfg.attn_cp_size != 1 or cfg.dcp_size != 1:
            raise ValueError(
                "DeepSeek-V4.1 Gaudi has no attention or decode context parallelism: pass "
                "--attn-cp-size 1 and --decode-cp-size 1 "
                f"(got attn_cp_size={cfg.attn_cp_size!r}, dcp_size={cfg.dcp_size!r})."
            )
        # Speculative decoding is a port, not a switch.  The attention
        # orchestrator is single-sequence and the reference's speculative path is
        # "not ported yet and fail closed" (attention.py:9-13,
        # dsv4_backend.py:12-14); three of the dspark kernels are triton-only with
        # no HPU path - fused_kv_write, commit_swa, sharded_greedy - and the
        # draft/KV plumbing is unwritten (STEP_LATENCY_NOTES.md 6.169-6.170).
        # Unlike the EP4 guard, which encoded a measured memory constraint
        # (6.162), this one records a backlog.  Opt-in so the serving path is
        # unchanged unless asked for, and expect it to fail until the port lands.
        if (
            cfg.speculative_algorithm is not None
            and os.environ.get("SGLANG_HPU_DSV41_SPECULATIVE", "0") != "1"
        ):
            raise ValueError(
                "DeepSeek-V4.1 Gaudi TP8 does not support speculative decoding. "
                "DSpark is being ported; SGLANG_HPU_DSV41_SPECULATIVE=1 overrides "
                "this guard for that work and will fail until it is complete."
            )
        require_single_request_cap(cfg, server_args)
        refuse_decode_pull_with_hierarchical_cache(cfg)
        # The routed experts are sharded EP8, i.e. one expert shard per TP rank.
        require_supported_expert_parallel(cfg, cfg.tp_size)
        # Gaudi has no TileLang or DeepGEMM: leaving these on makes the layer
        # dispatch into CUDA-only kernels (the MHC pre/post pair and the
        # prenorm GEMM). With them off the layer takes the torch MHC path.
        envs.SGLANG_OPT_USE_TILELANG_MHC_PRE.set(False)
        envs.SGLANG_OPT_USE_TILELANG_MHC_POST.set(False)
        envs.SGLANG_OPT_DEEPGEMM_HC_PRENORM.set(False)
    if cfg.enable_encoder_swa_bounded_replay:
        from sglang.srt.model_executor.cuda_graph_config import Backend

        incompatible = (
            ("non-CUDA hardware", not get_platform().is_cuda),
            (
                "prefill CUDA graphs",
                cfg.cuda_graph_config.prefill.backend != Backend.DISABLED,
            ),
            ("DP attention", cfg.enable_dp_attention),
            ("context parallelism", cfg.attn_cp_size > 1),
            ("external cache linker", cfg.enable_unified_cache_external_linker),
            ("unified memory", cfg.enable_unified_memory),
            ("PD disaggregation", cfg.disaggregation_mode != "null"),
            ("mixed prefill/decode", cfg.enable_mixed_chunk),
            ("LoRA", cfg.enable_lora),
            ("radix sessions", cfg.enable_session_radix_cache),
        )
        for feature, enabled in incompatible:
            if enabled:
                raise ValueError(
                    f"--enable-encoder-swa-bounded-replay does not support {feature} yet"
                )
        if (
            cfg.max_running_requests is None
            or cfg.max_running_requests <= 0
            or not cfg.chunked_prefill_size
            or cfg.chunked_prefill_size < 128
        ):
            raise ValueError(
                "encoder SWA replay requires explicit --max-running-requests and --chunked-prefill-size >= 128"
            )

    unsupported = (
        (
            "speculative decoding other than DSpark",
            cfg.speculative_algorithm is not None
            and str(cfg.speculative_algorithm).upper() != "DSPARK",
        ),
        ("HiSparse", cfg.enable_hisparse),
        ("the unified KV layout", is_unified_kv_triton()),
        # The trtllm-gen path has no uniform-FP8 pool for V4.1's ratio-1/2 layers.
        ("the trtllm DSv4 attention backend", cfg.dsv4_attn_backend == "trtllm"),
        ("two-batch overlap", cfg.enable_two_batch_overlap),
        # Pipeline parallelism is what 1Cat actually runs (TP2 x PP2), so it is not a
        # capability this model lacks - it is gated behind the same experimental switch as
        # the topology check above, because the raw checkpoint does not fit four cards.
        (
            "pipeline parallelism",
            cfg.pp_size > 1
            and os.environ.get("SGLANG_HPU_DSV41_EXPERIMENTAL_TOPOLOGY", "").lower()
            not in ("1", "true", "all"),
        ),
    )
    for feature, enabled in unsupported:
        if enabled:
            raise ValueError(
                f"DeepSeek-V4.1 does not support {feature} yet; disable it to "
                "serve this model."
            )

    if cfg.disaggregation_mode != "null" and cfg.speculative_algorithm is not None:
        from sglang.srt.speculative.ragged_verify import (
            RaggedVerifyMode,
            read_ragged_verify_mode,
        )

        if (
            read_ragged_verify_mode() is not RaggedVerifyMode.STATIC
            or cfg.disaggregation_transfer_backend != "mooncake"
            or cfg.dp_size != 1
            or cfg.enable_dp_attention
            or cfg.attn_cp_size != 1
            or cfg.dcp_size != 1
        ):
            raise ValueError(
                "DeepSeek-V4.1 DSpark PD requires static verify, Mooncake, "
                "DP=1 and CP=1. Both servers must enable DSpark with the same "
                "block size and TP size."
            )

    from sglang.srt.model_executor.cuda_graph_config import Backend, Phase, with_phase

    prefill_graph = cfg.cuda_graph_config.prefill
    if prefill_graph.backend != Backend.DISABLED and prefill_graph.max_seq_len is None:
        # The captured low-ratio indexer scores a static context width; 16k
        # keeps it inside the candidate window at under 1 ms per layer.
        declare_resolution(
            server_args,
            "validate_deepseek_v41_features",
            cuda_graph_config=with_phase(
                cfg.cuda_graph_config, Phase.PREFILL, max_seq_len=16 * 1024
            ),
        )
        logger.warning(
            "Setting cuda_graph_config[prefill].max_seq_len to 16384 for "
            "DeepSeek-V4.1; longer contexts run eager prefill."
        )

    if cfg.enable_decoder_swa_bounded_replay:
        from sglang.srt.model_executor.cuda_graph_config import Backend

        # Late layers see a per-request tail slice, not the captured prefill shape.
        incompatible = (
            (
                "the prefill CUDA graph",
                cfg.cuda_graph_config.prefill.backend != Backend.DISABLED,
            ),
            # input_ids_global is a DP-wide gather, so the tail slice cannot apply.
            ("DP attention", cfg.enable_dp_attention),
        )
        for feature, enabled in incompatible:
            if enabled:
                raise ValueError(
                    "--enable-decoder-swa-bounded-replay cannot be combined with "
                    f"{feature} yet; disable one of them."
                )
