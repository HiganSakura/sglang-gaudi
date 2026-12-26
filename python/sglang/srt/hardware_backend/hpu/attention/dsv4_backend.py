"""HPU (Intel Gaudi) attention backend for DeepSeek-V4.1.

This backend is the SGLang-side integration point for DeepSeek-V4.1 on Gaudi.
Construction fails closed: the native ``custom_deepseek_v41_*`` extension must
load, so a missing install surfaces as a startup error instead of silently
falling through to the CUDA TRT-LLM backend.

Compute runs through the ported
``sglang.srt.hardware_backend.hpu.dsv4.attention.PagedCSA2Attention``.  The
shared CSA2 state (compressed caches, selection buffers, page table, RoPE
tables) is built once per rank from the model config and the per-layer
orchestrators bind one layer's prepared weights.  Only the single-request (C1)
tensor-parallel profile is supported; request batches and speculative decode are
rejected.
"""

from __future__ import annotations

import logging
import os
from typing import TYPE_CHECKING, Dict, NamedTuple, Optional

import torch

from sglang.srt.distributed import get_tp_group
from sglang.srt.environ import envs
from sglang.srt.hardware_backend.hpu import native
from sglang.srt.hardware_backend.hpu.dsv4.attention import (
    PagedCSA2Attention,
)
from sglang.srt.hardware_backend.hpu.dsv4.geometry import (
    HEAD_DIM,
    INDEX_MME_HOT_TOKENS,
    NATIVE_WORK_TOKENS,
    PAGE_TOKENS,
    PREFILL_SEARCH_FLOOR,
    SEARCH_MIN_ROWS,
    SWA_ROWS,
    validate_geometry,
)
from sglang.srt.hardware_backend.hpu.dsv4.state import CACHE_PAGE_OFFSET, Dsv41SharedState
from sglang.srt.hardware_backend.hpu.dsv4.weights import (
    layer_weights_from_module,
    release_dequantized_sources,
)
from sglang.srt.hardware_backend.hpu.lazy import flush_lazy_graph
from sglang.srt.layers.attention.base_attn_backend import AttentionBackend
from sglang.srt.utils import is_hpu
from sglang.srt.utils.hf_transformers import get_rope_config

if TYPE_CHECKING:
    from sglang.srt.layers.radix_attention import RadixAttention
    from sglang.srt.model_executor.forward_batch_info import ForwardBatch
    from sglang.srt.model_executor.model_runner import ModelRunner

logger = logging.getLogger(__name__)

_TP_GROUP_NAME: Optional[str] = None


def _tp_group_name() -> str:
    """The tensor-parallel group's registry name.

    ``eager_all_reduce`` takes the group's name, not the coordinator - a custom
    op cannot carry an arbitrary object across the graph - so the lookup has to
    happen here, once, outside any capture.  :func:`warm_tp_group_name` runs it
    at model load; afterwards it is a module global read, and a lazy first call
    from inside a capture is the one thing this must not do.
    """
    global _TP_GROUP_NAME
    if _TP_GROUP_NAME is None:
        _TP_GROUP_NAME = get_tp_group().unique_name
    return _TP_GROUP_NAME


def warm_tp_group_name() -> None:
    """Resolve the name at load time, where a parallel context exists.

    Called from :func:`preload_dsv41_attention`, which runs from
    ``ModelRunner.load_model`` in a served process - long after the groups are
    built - *and* from the CPU unit tests, which load weights with no parallel
    context at all.  There ``get_tp_group()`` raises ("parallel name 'tp_group'
    has not been written in this process"), so absence is tolerated: the name is
    only ever *needed* by ``_eager_tp_all_reduce``, which resolves it lazily and
    raises the same error, with the same message, if it is genuinely missing.
    """
    try:
        _tp_group_name()
    except RuntimeError:
        pass


def _eager_tp_all_reduce(value: torch.Tensor) -> torch.Tensor:
    """All-reduce one attention output through the *eager* collective.

    Calls `_eager_all_reduce_body` directly rather than dispatching through
    `custom_op::eager_all_reduce`.  That op declares ``mutates_args=("tensor",)``
    and exists only to keep a Dynamo-*traced* region from breaking on the
    collective; under the lazy frontend this tree is not traced, so the
    indirection buys nothing.  Bypassing it changed nothing about the lazy boot's
    failure either (``dv4/STEP_LATENCY_NOTES.md`` 6.41) - it is kept because it is
    the simpler path, not because it fixed anything.
    """
    from sglang.srt.distributed.parallel_state import _eager_all_reduce_body

    _eager_all_reduce_body(value, _tp_group_name())
    return value


def _search_bucket(visible: int, maximum: int) -> int:
    """Bucket a visible prefix onto the prewarmed CSA2 search geometry."""
    if visible < 1 or visible > maximum:
        raise ValueError(
            f"V4.1 search bucket {visible} is outside the configured context {maximum}"
        )
    bucket = max(SEARCH_MIN_ROWS, 1 << (visible - 1).bit_length())
    return min(maximum, bucket)


def _missing_native(op: str, requirement: str) -> NotImplementedError:
    return NotImplementedError(
        f"DeepSeek-V4.1 Gaudi attention: {op} is not implemented yet. "
        f"Required native Gaudi support: {requirement}. "
        "See python/sglang/srt/hardware_backend/hpu/ for the integration point."
    )


def _dsv41_config(model_config) -> dict:
    """Extract the CSA2 config the shared state and orchestrator consume."""
    hf = model_config.hf_text_config
    # transformers v4 names the rotary knobs ``rope_scaling`` and v5 renamed
    # them to ``rope_parameters`` — where the base frequency moved too (see
    # ``configs/model_config.py``).  That is a genuine naming variant, so
    # resolve both spellings through the shared helper; every other field below
    # is part of the DeepSeek-V4.1 checkpoint schema and is read directly, so a
    # differently shaped checkpoint fails closed instead of silently taking a
    # default.
    rope_theta, scaling = get_rope_config(hf)
    scaling = scaling or {}
    return {
        "kv_source_layer_ids": list(hf.kv_source_layer_ids),
        "compress_ratios": list(hf.compress_ratios),
        "index_source_layer_ids": list(hf.index_source_layer_ids),
        "candidate_source_layer_id": int(hf.candidate_source_layer_id),
        "candidate_topk_blocks": int(hf.candidate_topk_blocks),
        "qk_rope_head_dim": int(hf.qk_rope_head_dim),
        "rope_theta": float(rope_theta),
        "compress_rope_theta": float(hf.compress_rope_theta),
        "rope_scaling": {
            "original_max_position_embeddings": int(
                scaling.get("original_max_position_embeddings", 0)
            ),
            "factor": float(scaling.get("factor", 1.0)),
            "beta_fast": int(scaling.get("beta_fast", 32)),
            "beta_slow": int(scaling.get("beta_slow", 1)),
        },
        "num_hidden_layers": int(hf.num_hidden_layers),
        "num_attention_heads": int(hf.num_attention_heads),
        "o_groups": int(hf.o_groups),
        "index_n_heads": int(hf.index_n_heads),
        "rms_norm_eps": float(hf.rms_norm_eps),
        "sliding_window": int(hf.sliding_window),
    }


# Where the load-time pass leaves the bindings it built, for the backend --
# constructed after the KV pool is sized -- to adopt (see
# ``preload_dsv41_attention``).
_PRELOAD_ATTR = "_dsv41_preloaded_bindings"



def hpu_decode_pull_tracing() -> bool:
    from sglang.srt.hardware_backend.hpu import decode_pull

    return decode_pull.tracing()


def hpu_decode_pull_trace(message: str) -> None:
    from sglang.srt.hardware_backend.hpu import decode_pull

    decode_pull.trace(message)

class _Dsv41Bindings(NamedTuple):
    """The CSA2 state and per-layer orchestrators bound at load time."""

    state: Dsv41SharedState
    orchestrators: Dict[int, PagedCSA2Attention]
    runtime_indexer: bool
    decoded_kv_state: bool


def _is_dsv41_checkpoint(model_config) -> bool:
    """Whether the loaded checkpoint is the V4.1 shape this backend serves.

    Keyed off the CSA2 source lists rather than the architecture string, so a
    V4.1 draft or a differently named wrapper still binds and the other
    checkpoints are left alone.
    """
    return hasattr(model_config.hf_text_config, "kv_source_layer_ids")


def _validate_dsv41_checkpoint(model_config, config: dict) -> None:
    """Fail closed on a checkpoint the native kernels were not built for.

    Runs before any shared state allocates to the bad shape.
    """
    validate_geometry(model_config.hf_text_config, model_config.head_dim, config)
    if config["num_hidden_layers"] < 1:
        raise ValueError("DeepSeek-V4.1 Gaudi requires num_hidden_layers>0")


def _env_flag(name: str) -> bool:
    """A boolean opt-in, defaulting off.

    Both of these switch the attention state to the decoded form 1Cat serves (SERVING_PERFORMANCE.md 313-B): the cache
    holds already-decoded copies, so a step no longer unpacks the whole sliding window and the selected compressed rows.
    They are opt-in because the alternative layout has to be built and written consistently - see the reuse-layer path.
    """
    import os

    return os.environ.get(name, "0").lower() in ("1", "true")


def _stage_layers(model_runner) -> tuple:
    """This PP stage's ``[start, end)`` decoder layers: its state holds only the sources those layers read."""
    model = getattr(model_runner.model, "model", model_runner.model)
    return model.start_layer, model.end_layer


def _dsv41_shared_state(
    *,
    config: dict,
    device: torch.device,
    max_length: int,
    runtime_indexer: bool,
    decoded_kv_state: bool,
    layers: tuple,
) -> Dsv41SharedState:
    """Build the per-rank CSA2 state every V4.1 attention layer of this stage reads.

    Only this stage's layers: every rank held every stage's compressed sources, 0.87 GiB per 1M tokens where PP0
    reads 0.52 and PP1 0.35 (SERVING_PERFORMANCE.md 460).
    """
    start, stop = layers
    for layer in range(start, stop):
        if config["compress_ratios"][layer]:
            source = max(s for s in config["kv_source_layer_ids"] if s <= layer)
            if source < start:
                raise ValueError(
                    f"layer {layer} reads compressed source {source}, which another PP stage holds; "
                    "the stage split must not cut a source from its readers"
                )
    return Dsv41SharedState(
        config,
        layer_start=start,
        layer_stop=stop,
        device=device,
        max_length=max_length,
        runtime_indexer=runtime_indexer,
        decoded_kv_state=decoded_kv_state,
    )


def _dsv41_attention_layer(module, *, config, device, shared) -> PagedCSA2Attention:
    """Bind one model attention layer's orchestrator from its loaded weights."""
    # Hand the module the shared state, because the draft's KV write needs the
    # platform's real-valued RoPE table and this is the only place that holds both
    # the module and the state (STEP_LATENCY_NOTES.md 6.188-6.190).  The target's
    # HPU attention keeps it as self.shared; the draft's module is model-level and
    # has no such handle, so it gets one here.
    module._hpu_shared_state = shared
    orchestrator = PagedCSA2Attention(
        weights=layer_weights_from_module(module),
        layer=module.layer_id,
        ratio=module.compress_ratio,
        heads=module.n_local_heads,
        groups=module.n_local_groups,
        # getattr, because not every attention module has an indexer: MQALayer
        # sets self.indexer in its own __init__ (deepseek_v4.py:1382), while
        # MqaAttentionBase - which DSparkAttention inherits - does not, so the
        # draft's attention has no such attribute at all.  A module with no
        # indexer has no index heads, which is what the None branch already says.
        index_heads=(getattr(module.indexer, "n_local_heads", 0)
                     if getattr(module, "indexer", None) is not None else 0),
        window=config["sliding_window"],
        eps=module.eps,
        shared=shared,
        candidate_source=config["candidate_source_layer_id"],
        device=device,
        # ``wo_b`` is a ``RowParallelLinear`` over the output groups, so this
        # rank holds only its own partial sum of the attention result.  The
        # CUDA path reduces inside that linear; the Gaudi path binds the raw
        # shard and projects it itself, so the sum has to happen here.  Without
        # it every rank keeps a different attention contribution and the
        # tensor-parallel replicas drift apart from the first layer on.
        # The deprecated ``tensor_model_parallel_all_reduce`` getter used to be
        # the reduce here, because its frame walk is a graph break and the break
        # was load-bearing: ``GroupCoordinator.all_reduce`` selects a different
        # collective under ``torch.compiler.is_compiling()``, and pulling the
        # reduce into the step capture on that path moved the served answers -
        # 2 of the 24 coherence prompts changed (``~/E98`` vs ``~/E99``,
        # ``dsv4/STEP_LATENCY_NOTES.md`` 6.17).  ``_eager_tp_all_reduce`` keeps
        # the arithmetic and drops the break: it hands the group *name* - a
        # string, so nothing object-shaped crosses the graph - to the opaque
        # ``eager_all_reduce`` op, whose body runs eagerly when the capture
        # replays and therefore takes exactly the uncompiled selection.
        reduce=(
            _eager_tp_all_reduce
            if getattr(module.wo_b, "reduce_results", False)
            else None
        ),
    )
    # Attached as well, because the draft's KV write needs the cache this
    # orchestrator owns - the HPU path stores with pack_swa and index_copy_ into
    # self.swa, not through the pool's FlashMLA writer (STEP_LATENCY_NOTES 6.192).
    module._hpu_orchestrator = orchestrator
    return orchestrator


def _is_dsv41_attention_layer(module) -> bool:
    """Whether a model module is one DeepSeek-V4.1 attention layer.

    The forward path hands the backend the layer's attention module; the
    load-time pass has to find the same modules from the model alone, so it
    matches the three attributes the bind reads on every one of them.
    """
    return (
        getattr(module, "layer_id", None) is not None
        and hasattr(module, "compress_ratio")
        and hasattr(module, "wo_b")
    )


def preload_dsv41_attention(model_runner: "ModelRunner") -> int:
    """Bind every V4.1 attention layer's orchestrator from the loader path.

    ``dsv41_attention`` binds lazily on the first forward, and the first
    forward runs after ``init_memory_pools`` has sized the KV pool: the
    orchestrator's dequantized projections and the shared CSA2 state would then
    be allocated out of the pool's budget instead of being charged against it.
    This pass runs from ``ModelRunner.load_model`` -- after the loader's
    ``process_weights_after_loading``, before the pool -- and leaves the
    bindings on the runner for the backend, built later, to adopt.

    Returns the number of layers bound, and 0 for a checkpoint this backend
    does not serve, so the caller can stay unconditional.  A missing native
    extension still raises here, at startup.
    """
    if not _is_dsv41_checkpoint(model_runner.model_config):
        return 0
    # Fail closed before binding anything: a missing extension must surface as
    # a startup error, never as an import or a first-token failure.
    native.load()
    # Same reason, one level up: the attention output reduce hands the group's
    # *name* to an opaque custom op, and reading it inside the step capture
    # would be a ``get_tp_group()`` frame walk - the very break this replaces.
    warm_tp_group_name()
    config = _dsv41_config(model_runner.model_config)
    _validate_dsv41_checkpoint(model_runner.model_config, config)
    device = torch.device(model_runner.device)
    state = _dsv41_shared_state(
        config=config,
        device=device,
        max_length=model_runner.model_config.context_len,
        runtime_indexer=_env_flag("SGLANG_HPU_DSV41_RUNTIME_INDEXER"),
        decoded_kv_state=_env_flag("SGLANG_HPU_DSV41_DECODED_KV_STATE"),
        layers=_stage_layers(model_runner),
    )
    orchestrators: Dict[int, PagedCSA2Attention] = {}
    for module in model_runner.model.modules():
        if _is_dsv41_attention_layer(module):
            orchestrators[module.layer_id] = _dsv41_attention_layer(
                module, config=config, device=device, shared=state
            )
    if not orchestrators:
        raise ValueError(
            "DeepSeek-V4.1 Gaudi attention preload found no attention layers on "
            "the loaded model; the layer predicate is out of date."
        )
    # Opt-in: the FP8 sources are a second copy of every dequantized projection,
    # about 1.3 GiB per TP2 rank, which the first PP prefill needs as headroom.
    if os.environ.get("SGLANG_HPU_DSV41_RELEASE_ATTN_SOURCE", "0") == "1":
        released = sum(
            release_dequantized_sources(module)
            for module in model_runner.model.modules()
            if _is_dsv41_attention_layer(module)
        )
        logger.info(
            "DeepSeek-V4.1 Gaudi attention preload: released %.2f GiB of FP8 sources",
            released / 2**30,
        )
    setattr(
        model_runner,
        _PRELOAD_ATTR,
        _Dsv41Bindings(state, orchestrators, False, False),
    )
    # Lazy mode: the bind queues one host-to-device copy per prepared tensor,
    # and the bridge's argument-spec dimension budget is a whole-graph limit;
    # materialize them here rather than inside the first forward's graph.  A
    # no-op in eager mode.
    flush_lazy_graph()
    logger.info(
        "DeepSeek-V4.1 Gaudi attention preload: bound %d layers",
        len(orchestrators),
    )
    return len(orchestrators)


def _dump_params_for_diagnosis(model_runner: "ModelRunner") -> None:
    """Save selected loaded parameters to ``$SGLANG_HPU_DSV41_DUMP_PARAMS`` (diagnosis only).

    Compares a prepared-weight boot with a checkpoint boot: layers 0 and 20, the
    top-level tensors, and the first two local experts of each expert plane.
    """
    directory = os.environ.get("SGLANG_HPU_DSV41_DUMP_PARAMS", "").strip()
    if not directory:
        return
    layers = {
        int(part)
        for part in os.environ.get("SGLANG_HPU_DSV41_DUMP_LAYERS", "0,20").split(",")
        if part.strip()
    }
    out = {}
    for name, tensor in list(model_runner.model.named_parameters()) + list(
        model_runner.model.named_buffers()
    ):
        if tensor is None or "visual" in name or "vision" in name or "cos_sin_cache" in name:
            continue
        parts = name.split(".")
        if "layers" in parts:
            index = parts[parts.index("layers") + 1]
            if not index.isdigit() or int(index) not in layers:
                continue
        value = tensor.detach()
        if ".experts." in name and value.ndim == 3:
            value = value[:2]
        if value.numel() * value.element_size() > 64 * 2**20:
            flat = value.reshape(-1)
            step = max(1, flat.numel() // (4 * 2**20))
            out[name + "#sample"] = flat[::step].to("cpu").clone()
            continue
        out[name] = value.to("cpu").clone()
    os.makedirs(directory, exist_ok=True)
    path = os.path.join(
        directory, f"tp{model_runner.tp_rank}_pp{model_runner.pp_rank}.pt"
    )
    torch.save(out, path)
    logger.info("dumped %d parameters to %s", len(out), path)


def _dequantize_small_fp8_linears(model) -> int:
    """Run the shared experts and Engram wkv as plain bf16 ``F.linear``.

    On HPU every block-FP8 linear goes through ``sglang_hpu::w8a8_block_fp8_linear``, a ``custom_op`` registered opaque
    on purpose: the compile backend leaves it to the dispatcher, whose body runs eagerly at replay.  That splits the
    graph and costs ~0.3 ms per call, and its callers are exactly the small ones - the two shared-expert projections and
    the Engram ``wkv`` - where the matmul itself is 0.01-0.02 ms.  Dequantising them once here lets them be ordinary
    graph nodes.

    Memory does not grow: the runtime already keeps a bf16 copy per weight through ``dequantize_block_fp8_cached``, and
    this drops the FP8 weight and its scales in exchange (SERVING_PERFORMANCE.md 329).
    """
    import torch
    from sglang.srt.layers.quantization.unquant import UnquantizedLinearMethod
    from sglang.srt.hardware_backend.hpu.linear_fp8 import dequantize_block_fp8

    converted = 0
    for name, module in model.named_modules():
        if "shared_experts" not in name and not name.endswith("engram"):
            continue
        for linear_name in ("gate_up_proj", "down_proj", "wkv"):
            linear = getattr(module, linear_name, None)
            weight = getattr(linear, "weight", None) if linear is not None else None
            scale = getattr(linear, "weight_scale_inv", None) if linear is not None else None
            quant_method = getattr(linear, "quant_method", None) if linear is not None else None
            block_size = None
            config = getattr(quant_method, "quant_config", None)
            if config is not None:
                block_size = getattr(config, "weight_block_size", None)
            if weight is None or scale is None or block_size is None:
                continue
            if weight.dtype != torch.float8_e4m3fn:
                continue
            expanded = dequantize_block_fp8(weight, scale, block_size)
            linear.weight = torch.nn.Parameter(expanded, requires_grad=False)
            linear.weight_scale_inv = None
            linear.quant_method = UnquantizedLinearMethod()
            converted += 1
    if converted:
        logger.info(
            "DeepSeek-V4.1 Gaudi: %d small block-FP8 projections dequantized to bf16 "
            "(shared experts, Engram wkv) so they run inside the graph",
            converted,
        )
    return converted


def preload_dsv41_weights(model_runner: "ModelRunner") -> None:
    """Bind the HPU DeepSeek-V4.1 weight-derived state at load time.

    Both the attention orchestrators and the routed-expert operator ABI are
    derived from the layers' loaded weights, so both are bound here -- once,
    from the loader path, before the KV pool is sized.  Gated on the platform
    and the checkpoint here as well as at the call site, so an HPU deployment
    of another checkpoint returns without touching anything.
    """
    if not is_hpu() or not _is_dsv41_checkpoint(model_runner.model_config):
        return
    _dump_params_for_diagnosis(model_runner)
    from sglang.srt.utils.offloader import NoopOffloader, get_offloader

    if not isinstance(get_offloader(), NoopOffloader):
        # An offloaded deployment keeps no resident weights to bind: its
        # per-forward staging is what puts them on the device, so the lazy
        # per-layer bind stays the only correct one there.
        logger.info(
            "DeepSeek-V4.1 Gaudi weight preload skipped: the weights are "
            "offloaded and are staged per forward."
        )
        return
    # This preload builds the target's prepared operator ABI (q16 planes, the HPU MoE) from the target's layers.  A draft
    # (nextn/DSpark) model has its own stages and its own expert geometry, so the target's repack does not apply to it:
    # `ValueError: repack destination must be int16 (128, 36, 163840), got (128, 36, 2560)` came from repacking a stage's
    # experts as if they were the target's planes (SERVING_PERFORMANCE.md 649).
    if not (hasattr(model_runner.model, "layers") or hasattr(getattr(model_runner.model, "model", None), "layers")):
        logger.info(
            "DeepSeek-V4.1 Gaudi preload skipped: this is a draft model, not the target; its weights are its own loader's"
        )
        return
    _dequantize_small_fp8_linears(model_runner.model)
    preload_dsv41_attention(model_runner)
    # DP-X: the expert pool is built and bound here, after the weights are loaded and before the operators are built
    # from the layers' planes - the only window in which binding means anything (EXPERT_RESIDENCY_PLAN.md, "where the
    # pool is installed").  A single-replica serve returns from it untouched.
    from sglang.srt.hardware_backend.hpu.dsv4.host_tier import install_expert_pool

    # The pool's slot geometry is the *target's*: it replaces each MoE layer's expert planes with the 25-slot buffer the
    # residency cache pages into.  A draft (nextn/DSpark) model shares the target's transformer and owns only its stages, so
    # patching the pool onto it makes its own loader write 384 experts into 25 slots - `IndexError: index 100 is out of bounds
    # for dimension 0 with size 25`, raised inside FusedMoE's weight loader (SERVING_PERFORMANCE.md 649).
    _is_target = hasattr(model_runner.model, "layers") or hasattr(
        getattr(model_runner.model, "model", None), "layers"
    )
    if _is_target:
        install_expert_pool(model_runner.model)

    from sglang.srt.hardware_backend.hpu.moe import preload_hpu_mxfp4_moe

    preload_hpu_mxfp4_moe(model_runner.model)
    # Same lazy-mode bound as the attention half (see above).
    flush_lazy_graph()


class DeepseekV4HpuAttnBackend(AttentionBackend):
    """Gaudi backend for DeepSeek-V4.1 (TP8 C1)."""

    # Gaudi runs eager C1; no captured metadata is exposed to a graph.
    use_captured_forward_metadata_for_breakable_cuda_graph: bool = False
    needs_cpu_seq_lens: bool = True

    def __init__(
        self,
        model_runner: ModelRunner,
        *,
        runtime_indexer: bool = False,
        decoded_kv_state: bool = False,
    ):
        super().__init__()
        # Fail closed before touching any device state: a missing native
        # extension must surface as a startup error, never as a CUDA import.
        self._native_extension = native.load()
        if runtime_indexer:
            native.require_ops(native.RUNTIME_INDEXER_OPS, "runtime indexer")
        if decoded_kv_state:
            native.require_ops(native.DECODED_KV_OPS, "decoded KV state")

        self.model_runner = model_runner
        self.device = torch.device(model_runner.device)
        # The orchestrator dict and its companions.  dsv41_attention() reads this
        # with .get() and preload_dsv41_attention() populates it with .update(),
        # but nothing created it - so the first call raised AttributeError from
        # dsv4_backend.py:574, which is reached through forward_dsv41_layer and
        # therefore only when speculation is on (STEP_LATENCY_NOTES.md 6.233).
        self._dsv41_attention: dict = {}
        self._dsv41_state = None
        self._dsv41_search_length = None

        self.softmax_scale: float = HEAD_DIM**-0.5
        self.page_size: int = model_runner.page_size
        self.max_context_len: int = model_runner.model_config.context_len
        self.forward_metadata: Optional[object] = None
        self._dsv41_search_length: Optional[int] = None

        self.dsv41_config = _dsv41_config(model_runner.model_config)
        _validate_dsv41_checkpoint(model_runner.model_config, self.dsv41_config)
        self._dsv41_state: Optional[Dsv41SharedState] = None
        self._dsv41_runtime_indexer = runtime_indexer
        self._dsv41_decoded_kv_state = decoded_kv_state

        self._dsv41_attention: Dict[int, PagedCSA2Attention] = {}
        self._adopt_preloaded_bindings()
        self._maybe_enable_slots()

        logger.info(
            "DeepSeek-V4.1 Gaudi attention backend initialized "
            "(TP8 C1; %d layers, %d compressed sources).",
            self.dsv41_config["num_hidden_layers"],
            len(self.dsv41_config["kv_source_layer_ids"]),
        )

    @property
    def token_to_kv_pool(self):
        """The token pool the model runner built.

        ``get_token_to_kv_pool()`` reads ``get_attn_backend().token_to_kv_pool``
        (model_executor/forward_context.py:71); this backend did not expose it,
        so the DSpark decode path raised AttributeError
        (STEP_LATENCY_NOTES.md 6.229-6.233).
        """
        return self.model_runner.token_to_kv_pool

    @property
    def req_to_token_pool(self):
        """The request-to-token pool, the other attribute forward_context reads."""
        return self.model_runner.req_to_token_pool

    def get_swa_out_cache_loc(self, forward_batch: ForwardBatch) -> torch.Tensor:
        """SWA cache locations for this batch.

        This is an interface method the target model calls
        (deepseek_v4.py:1647) and each device backend implements for itself -
        deepseek_v4_backend.py:3227, deepseek_v4_backend_hip_radix.py:1878,
        ascend_dsv4_backend.py:2191 - while the HPU backend did not, so the
        speculative decode path raised AttributeError the moment the target's
        KV write ran.

        The CUDA implementation caches the translation in its attention
        metadata and falls back to the pool's own mapping; the HPU path stores
        into the SWA ring by position, so the pool's mapping is the
        authoritative one here and is used directly.
        """
        return self.token_to_kv_pool.translate_loc_from_full_to_swa(
            forward_batch.out_cache_loc
        )

    # ------------------------------------------------------------------
    # Forward metadata (eager C1: only the search bucket is derived)
    # ------------------------------------------------------------------

    def _publish_search_length(self) -> None:
        """Hand the step's search bucket to every bound orchestrator.

        Each orchestrator carries the bucket as an attribute and the attention
        body reads it many times, so the per-step update has to happen - but it
        must not happen *inside* the decode capture: Dynamo refuses the
        ``STORE_ATTR`` on the msgspec Struct, and with ``fullgraph=True`` that
        was the first unsupported construct after the engram probe
        (``STEP_LATENCY_NOTES.md`` 6.26, ``~/E117``).  Metadata init runs before
        the forward and outside any capture, so publishing there writes the
        same value at a point the tracer never sees.  A layer bound after the
        publish takes the current bucket in :meth:`dsv41_attention`.
        """
        length = self._dsv41_search_length
        from sglang.srt.hardware_backend.hpu.dsv4 import capture as hpu_dsv4_capture

        # The step program's fast replay keys its graph variant on this bucket (518).
        hpu_dsv4_capture.publish_search_bucket(length)
        if length is None:
            return
        # getattr, because the orchestrator dict is built by the preload and by
        # the lazy binding in dsv41_attention() below, so it may not exist yet
        # when this runs - which is what the AttributeError was about.  The name
        # keeps its leading underscore: dsv41_attention() without one is the
        # *method*, and reading it here is what produced "'function' object has
        # no attribute 'values'" (STEP_LATENCY_NOTES.md 6.231-6.232).
        for attention in (getattr(self, "_dsv41_attention", None) or {}).values():
            attention.search_length = length
            attention.bind_rotary()

    def _publish_visible(self, forward_batch: ForwardBatch) -> None:
        """Hand the step's longest visible prefix to the shared state (``Dsv41SharedState.prefill_visible``)."""
        if self._dsv41_state is not None:
            seq_lens_cpu = forward_batch.seq_lens_cpu
            self._dsv41_state.prefill_visible = (
                None
                if forward_batch.forward_mode.is_idle() or seq_lens_cpu is None or seq_lens_cpu.numel() == 0
                else int(seq_lens_cpu.max().item())
            )

    def _maybe_reset_request_state(self, forward_batch: ForwardBatch) -> None:
        """Clear the single-request state when an extend starts a request at position 0 (``reset_request_state``)."""
        prefix = forward_batch.extend_prefix_lens_cpu
        if self._dsv41_state is not None and self._dsv41_state.slotted:
            if forward_batch.forward_mode.is_extend() and prefix:
                from sglang.srt.hardware_backend.hpu.dsv4.state import reset_request_slot

                attentions = (getattr(self, "_dsv41_attention", None) or {}).values()
                for row, length in enumerate(prefix):
                    slot = self._dsv41_state.step_slots_host[row]
                    if int(length) == 0:
                        reset_request_slot(self._dsv41_state, attentions, slot)
                        self._dsv41_packed_rows.discard(slot)
                    elif slot in self._dsv41_state.fresh_slots:
                        # A request starting on a cached prefix (a chunk continuation keeps its row's generation).
                        self._restore_prefix_window(row, int(length))
            return
        if (
            self._dsv41_state is None
            or not forward_batch.forward_mode.is_extend()
            or not prefix
            or any(int(length) != 0 for length in prefix)
        ):
            return
        from sglang.srt.hardware_backend.hpu.dsv4.state import reset_request_state

        reset_request_state(self._dsv41_state, (getattr(self, "_dsv41_attention", None) or {}).values())

    def _digest_pending_store(self) -> None:
        """Digest the rows the last extend stored (layer 0), per full slot: ``_swa_digest[full] = (swa, sha)``."""
        import hashlib

        pending = getattr(self, "_pending_store", None)
        self._pending_store = None
        if pending is None:
            return
        full, swa, prefix, slot = pending
        digests = getattr(self, "_swa_digest", None)
        if digests is None:
            digests = self._swa_digest = {}
        from sglang.srt.hardware_backend.hpu.dsv4.hpu_math import pack_swa

        rows = pack_swa(self._dsv41_state.swa_store[0].index_select(0, torch.tensor(swa, dtype=torch.int64, device=self.device)))
        raw = rows.to("cpu").numpy()
        # The ring rows the extend committed for the same tokens (layer 0, the working row if it is still live, else
        # the pool row), against the stored rows: the restore copies the store, so the two must agree byte for byte.
        state = self._dsv41_state
        name = f"layer{state.layer_start}.swa"
        ring = state.work_state[0][name] if state._kept.get(0) == slot else state.row_state[name][slot]
        from sglang.srt.hardware_backend.hpu.dsv4.geometry import SWA_ROWS
        positions = torch.tensor([(prefix + i) % SWA_ROWS for i in range(len(full))], dtype=torch.int64, device=self.device)
        ring_raw = ring.index_select(0, positions).to("cpu").numpy()
        same = int(sum((a == b).all() for a, b in zip(raw, ring_raw)))
        logger.info(
            "dsv4 swa-store: extend prefix=%d tokens=%d: stored rows equal to the ring rows for %d (ring read from %s)",
            prefix, len(full), same, "the working row" if state._kept.get(0) == slot else "the pool row",
        )
        for f, w, r in zip(full, swa, raw):
            digests[int(f)] = (int(w), hashlib.sha1(r.tobytes()).hexdigest()[:12])

    def _check_restore_rows(self, full: torch.Tensor, swa: torch.Tensor) -> None:
        """At a restore: do the mapping's slots hold the rows stored for these full slots?  And the recorded slots?"""
        import hashlib

        digests = getattr(self, "_swa_digest", None) or {}
        full_host, swa_host = full.to("cpu").tolist(), swa.to("cpu").tolist()
        known = [f for f in full_host if f in digests]
        if not known:
            logger.info("dsv4 swa-store: restore check: none of %d full slots were stored in this process", len(full_host))
            return
        store = self._dsv41_state.swa_store[0]
        from sglang.srt.hardware_backend.hpu.dsv4.hpu_math import pack_swa

        at_mapping = pack_swa(store.index_select(0, swa.to(torch.int64))).to("cpu").numpy()
        recorded = torch.tensor([digests[f][0] if f in digests else 0 for f in full_host], dtype=torch.int64, device=self.device)
        at_recorded = pack_swa(store.index_select(0, recorded)).to("cpu").numpy()
        same_map = same_rec = moved = 0
        for f, w, a, b in zip(full_host, swa_host, at_mapping, at_recorded):
            if f not in digests:
                continue
            rec_slot, sha = digests[f]
            same_map += hashlib.sha1(a.tobytes()).hexdigest()[:12] == sha
            same_rec += hashlib.sha1(b.tobytes()).hexdigest()[:12] == sha
            moved += rec_slot != w
        logger.info(
            "dsv4 swa-store: restore check: %d stored tokens, mapping differs from the stored slot for %d, rows match "
            "at the mapping's slot %d, at the stored slot %d",
            len(known), moved, same_map, same_rec,
        )

    def _restore_prefix_window(self, row: int, prefix: int) -> None:
        """Start a request on a cached prefix of ``prefix`` tokens: its ring and decoded-SWA mirror get the prefix's
        trailing window from the SWA row store, by the prefix tokens' SGLang SWA slots; the compressed caches are the
        prefix's own pages, and the decoded mirrors of those pages are rebuilt from them (1Cat's
        ``_restore_decoded``), so the request decodes on the ordinary path at its own bucket (SERVING_PERFORMANCE.md
        469: sent down the packed path at the 1M bucket instead, a short request decoded wrongly).
        """
        from sglang.srt.hardware_backend.hpu.dsv4.geometry import INDEX_HEAD_DIM
        from sglang.srt.hardware_backend.hpu.dsv4.hpu_math import pack_swa, unpack_fp4, unpack_swa
        from sglang.srt.hardware_backend.hpu.dsv4.state import reset_request_slot

        state = self._dsv41_state
        slot = state.step_slots_host[row]
        attentions = list((getattr(self, "_dsv41_attention", None) or {}).values())
        reset_request_slot(state, attentions, slot)
        window = min(prefix, SWA_ROWS)
        full = self.model_runner.req_to_token_pool.req_to_token[slot, prefix - window : prefix]
        swa = self.token_to_kv_pool.translate_loc_from_full_to_swa(full).to(torch.int64)
        if envs.SGLANG_HPU_DSV4_DEBUG_SWA_STORE.get():
            self._digest_pending_store()
            self._check_restore_rows(full, swa)
            host, full_host = swa.to("cpu").tolist(), full.to("cpu").tolist()
            logger.info(
                "dsv4 swa-store: restore prefix=%d window=%d full[:4]=%s full[-4:]=%s swa[:4]=%s swa[-4:]=%s "
                "zeros=%d negatives=%d",
                prefix, window, full_host[:4], full_host[-4:], host[:4], host[-4:], host.count(0),
                sum(v < 0 for v in host),
            )
        ring_rows = (torch.arange(prefix - window, prefix, device=swa.device) % SWA_ROWS).to(torch.int64)
        for attention in attentions:
            # The store holds bf16 rows; the ring takes them packed, as the chunk that wrote them packed its own.
            packed = pack_swa(state.swa_store[attention.layer - state.layer_start].index_select(0, swa))
            state.state_of_slot(attention._row_name("swa"), slot).index_copy_(0, ring_rows, packed)
            if state.decoded_kv_state:
                state.state_of_slot("shared.decoded_swa", slot).index_copy_(
                    0, ring_rows + attention.decoded_swa_offset, unpack_swa(packed)
                )
        # The decoded mirrors of the prefix's compressed rows, from its pages: the first DECODED_ROWS rows of each
        # source's main cache and the hot-bucket rows of its index cache, the rows the decoded path reads.
        state.dirty_slots.add(slot)
        state.cursor["row"] = row
        try:
            for source, cache in state.sources.items():
                for name, packed, width, group in (
                    ("decoded_main", cache.main, HEAD_DIM, 16),
                    ("decoded_index_hot", cache.index, INDEX_HEAD_DIM, 32),
                ):
                    mirror_name = f"shared.sources.{source}.{name}"
                    if mirror_name not in state.row_state:
                        continue
                    mirror = state.state_of_slot(mirror_name, slot)
                    count = min(prefix // cache.ratio, mirror.shape[0])
                    if count <= 0:
                        continue
                    logical = state.row_ids(0, count, mirror.device)
                    physical = state.physical_rows(logical, cache.ratio)
                    rows = packed.index_select(0, physical.flatten().long())
                    mirror[:count].copy_(unpack_fp4(rows, width, group))
        finally:
            state.cursor["row"] = None
        self._dsv41_packed_rows.discard(slot)
        logger.info(
            "dsv4 slots: prefix hit of %d tokens on pool row %d: window of %d tokens and the decoded mirrors restored",
            prefix, slot, window,
        )

    def export_request_state(self, slot: int, length: int) -> dict:
        """This stage's state of the request in pool row ``slot`` with ``length`` prompt tokens, as host tensors (the
        prefill side of the PD handover).

        Only what decode reads: the compressed caches up to the request's prompt, no per-step scratch.  With slots
        from its bank row and its pages; otherwise from the one request's buffers.
        """
        from sglang.srt.hardware_backend.hpu.dsv4.state import export_request_slot, export_request_state

        if self._dsv41_state.slotted:
            tokens = self.model_runner.req_to_token_pool.req_to_token[slot, :length:PAGE_TOKENS]
            pages = torch.div(tokens, PAGE_TOKENS, rounding_mode="floor").tolist()
            return export_request_slot(
                self._dsv41_state, list((getattr(self, "_dsv41_attention", None) or {}).values()), slot, pages
            )
        return export_request_state(
            self._dsv41_state,
            list((getattr(self, "_dsv41_attention", None) or {}).values()),
            visible=self._dsv41_state.prefill_visible,
        )

    def import_request_state(self, saved: dict, slot: int, pages) -> None:
        """Write an exported state into this stage's state (the decode side of the PD handover).

        With slots, into request-pool row ``slot``'s banks and the request's SGLang ``pages``; otherwise into the
        one request's buffers, and the stage must be idle.
        """
        from sglang.srt.hardware_backend.hpu.dsv4.state import import_request_slot, import_request_state

        attentions = list((getattr(self, "_dsv41_attention", None) or {}).values())
        if self._dsv41_state.slotted:
            import_request_slot(self._dsv41_state, attentions, saved, slot, pages)
            self._dsv41_packed_rows.discard(int(slot))
            # The decode instance allocates the pool row before the import lands, so the request's first step
            # would see a row whose generation it has not recorded and clear it - the imported ring and mirrors with
            # it (the split's short prompts were wrong while the 29k recall, reading the pages, was right;
            # SERVING_PERFORMANCE.md 468).  Recording the generation here makes the import the row's start.
            self._dsv41_state.slot_generation[int(slot)] = int(
                self.model_runner.req_to_token_pool.req_generation[int(slot)]
            )
        else:
            import_request_state(self._dsv41_state, attentions, saved)

    def holds_one_request(self) -> bool:
        return not self._dsv41_state.slotted

    def _maybe_roundtrip_request_state(self, forward_batch: ForwardBatch) -> None:
        """``SGLANG_HPU_DSV4_DEBUG_STATE_ROUNDTRIP``: export, reset and re-import the state at a first decode step."""
        mode = forward_batch.forward_mode
        previous, self._dsv41_last_mode_extend = getattr(self, "_dsv41_last_mode_extend", False), mode.is_extend()
        if not (envs.SGLANG_HPU_DSV4_DEBUG_STATE_ROUNDTRIP.get() and mode.is_decode() and previous):
            return
        if self._dsv41_state is None:
            return
        import time as _time

        from sglang.srt.hardware_backend.hpu.dsv4.state import (
            export_request_state,
            import_request_state,
            reset_request_state,
        )

        attentions = list((getattr(self, "_dsv41_attention", None) or {}).values())
        start = _time.perf_counter()
        saved = export_request_state(self._dsv41_state, attentions)
        exported = _time.perf_counter()
        reset_request_state(self._dsv41_state, attentions)
        import_request_state(self._dsv41_state, attentions, saved)
        torch.hpu.synchronize()
        logger.info(
            "DeepSeek-V4.1 state roundtrip: %d tensors, %.1f MiB, export %.2f s, import %.2f s",
            len(saved),
            sum(v.numel() * v.element_size() for v in saved.values()) / 2**20,
            exported - start,
            _time.perf_counter() - exported,
        )

    def init_forward_metadata(self, forward_batch: ForwardBatch) -> None:
        self.forward_metadata = None
        self._dsv41_search_length = (
            None
            if forward_batch.forward_mode.is_idle()
            else self._search_length(forward_batch)
        )
        self._publish_search_length()
        self._publish_visible(forward_batch)
        self._publish_slots(forward_batch)
        self._maybe_reset_request_state(forward_batch)
        self._load_slot_rows(forward_batch)
        self._maybe_dump_state(forward_batch)
        self._maybe_roundtrip_request_state(forward_batch)
        if self._dsv41_state is not None:
            self._dsv41_state.begin_forward()

    def init_forward_metadata_out_graph(
        self, forward_batch: ForwardBatch, in_capture: bool = False
    ) -> None:
        self.forward_metadata = None
        self._dsv41_search_length = (
            None
            if forward_batch.forward_mode.is_idle()
            else self._search_length(forward_batch)
        )
        self._publish_search_length()
        self._publish_visible(forward_batch)
        self._publish_slots(forward_batch)
        self._maybe_reset_request_state(forward_batch)
        self._load_slot_rows(forward_batch)
        self._maybe_dump_state(forward_batch)
        self._maybe_roundtrip_request_state(forward_batch)
        if self._dsv41_state is not None:
            self._dsv41_state.begin_forward()

    def init_forward_metadata_in_graph(self, forward_batch: ForwardBatch) -> None:
        return None

    def _search_length(self, forward_batch: ForwardBatch) -> int:
        """Bucket the step's visible prefix from the host, without a D2H read.

        ``needs_cpu_seq_lens`` keeps the CPU mirror of ``seq_lens`` available,
        and ``seq_lens`` is the post-step length of every request, so the CSA2
        search bucket follows from host data.  The per-layer path used to read
        ``positions`` back from the device, which cost one sync per layer per
        step and would have broken a captured recipe.
        """
        seq_lens_cpu = forward_batch.seq_lens_cpu
        if seq_lens_cpu is None or seq_lens_cpu.numel() == 0:
            raise ValueError(
                "DeepSeek-V4.1 Gaudi attention requires forward_batch.seq_lens_cpu "
                "(the backend advertises needs_cpu_seq_lens=True)."
            )
        visible = int(seq_lens_cpu.max().item())
        if forward_batch.forward_mode.is_extend() and envs.SGLANG_HPU_DSV41_PREFILL_FULL_SEARCH.get():
            # One prefill search geometry up to PREFILL_SEARCH_FLOOR, so static prefill compiles per row bucket
            # only: 1Cat's runtime indexer keeps one fixed-capacity CSA2 graph for every length.  Positions past
            # the prefix are masked as they are in any partly filled bucket.  Decode keeps its buckets: its
            # graphs are cheap to capture and its cost follows the bucket (SERVING_PERFORMANCE.md 431).  Past the
            # floor the buckets resume: a 1M context searched in full for every chunk would cost the whole
            # context each time (SERVING_PERFORMANCE.md 432).
            visible = max(visible, min(PREFILL_SEARCH_FLOOR, self.max_context_len))
        bucket = _search_bucket(visible, self.max_context_len)
        floor = envs.SGLANG_HPU_DSV41_DECODE_SEARCH_FLOOR.get()
        if floor > 0 and forward_batch.forward_mode.is_decode():
            # Contexts under the floor share the floor's graph: no 1024- or 2048-token graph is captured while
            # serving (503).
            bucket = max(bucket, _search_bucket(min(floor, self.max_context_len), self.max_context_len))
        if forward_batch.forward_mode.is_decode() and self._dsv41_state is not None and self._dsv41_state.slotted:
            bucket = self._sticky_decode_bucket(forward_batch, bucket)
            # Host-side only: the decode bucket's changes, with the rows and the packed set (518).
            last = self.__dict__.get("_dsv41_last_bucket")
            if last != bucket:
                self._dsv41_last_bucket = bucket
                logger.info(
                    "dsv4 decode bucket %s -> %d: visible %d, rows %s, packed rows %s",
                    last, bucket, visible, [int(r) for r in forward_batch.req_pool_indices_cpu],
                    sorted(self._dsv41_packed_rows),
                )
        if (
            forward_batch.forward_mode.is_decode()
            and self._dsv41_state.runtime_indexer
            and bucket > INDEX_MME_HOT_TOKENS
        ):
            # Past the hot bucket every decode branch is the same and the runtime indexer reads the fixed capacity
            # (``self.length``), so only the integer differed between buckets - and the step guarded on it, compiling
            # again for every new context size on first use (~60 s each, SERVING_PERFORMANCE.md 440).  One value is
            # one decode graph for every longer context, as 1Cat's runtime indexer keeps one fixed-capacity graph.
            # The state's flag is the one the orchestrators run on; the backend's own ``_dsv41_runtime_indexer`` is
            # the constructor default (False) on the registry path, so gating on it never canonicalized anything.
            return self.max_context_len
        return bucket

    # ------------------------------------------------------------------
    # CSA2 orchestration
    # ------------------------------------------------------------------

    def _sticky_decode_bucket(self, forward_batch: ForwardBatch, bucket: int) -> int:
        """With slots, a request that decoded past the hot bucket keeps the packed path for the rest of its life.

        The step's bucket is its longest prefix, so a short request decoding beside a long one takes the packed path,
        which does not keep the decoded mirrors (``decoded_main``, ``decoded_index_hot``, ``decoded_swa``) current.
        Alone again, its own bucket would put it back on the decoded path over stale mirrors.  Alone, a request's
        bucket only grows, so it never returns; with slots the same holds by keeping a packed request on the packed
        path (its rows are read from the paged caches, so the answer is the same).  Host bookkeeping per pool row.
        """
        rows = forward_batch.req_pool_indices_cpu
        if rows is None:
            raise ValueError("slotted DeepSeek-V4.1 decode needs forward_batch.req_pool_indices_cpu")
        rows = [int(row) for row in rows]
        if bucket <= INDEX_MME_HOT_TOKENS and any(row in self._dsv41_packed_rows for row in rows):
            bucket = self.max_context_len
        if bucket > INDEX_MME_HOT_TOKENS:
            self._dsv41_packed_rows.update(rows)
        return bucket

    def _maybe_enable_slots(self) -> None:
        """Concurrent decode: per-request state slots when the server runs more than one request.

        The state holds one request otherwise.  A decode step's rows each run as a request on the native single-row
        path (``PagedCSA2Attention.forward``), so a step holds at most ``NATIVE_WORK_TOKENS`` requests.
        """
        if not envs.SGLANG_HPU_DSV41_SLOTS.get():
            return
        # This card's requests: the scheduler divides --max-running-requests among the cards under DP attention, and the
        # request pool is sized with this card's share.
        requests = self.model_runner.req_to_token_pool.size
        if requests <= 1:
            return
        if requests > NATIVE_WORK_TOKENS:
            raise ValueError(
                f"DeepSeek-V4.1 Gaudi decodes at most {NATIVE_WORK_TOKENS} requests a step; "
                f"--max-running-requests is {requests}"
            )
        state = self.shared_state()
        # Request-pool rows decoding on the packed path (``_sticky_decode_bucket``); a row leaves when a new request
        # takes it (an extend from position 0 or a handover import).
        self._dsv41_packed_rows = set()
        pool = self.model_runner.req_to_token_pool.req_to_token
        if self.page_size != PAGE_TOKENS or pool.shape[1] < state.block_table.shape[0] * PAGE_TOKENS:
            raise ValueError(
                f"slotted DeepSeek-V4.1 attention addresses SGLang's {PAGE_TOKENS}-token pages; page size "
                f"{self.page_size}, request rows of {pool.shape[1]} tokens"
            )
        # The compressed caches keep the one-request geometry - a null page 0 and one page per PAGE_TOKENS of context
        # - because the native prefill gather validates a cache against the page table it is handed ("Invalid bounded
        # prefill index-key gather shape/dtype/ratio", SERVING_PERFORMANCE.md 462), and that table is one row of
        # ``step_tables``, as long as ``block_table``.  So SGLang's token pool has to fit the context: its highest
        # page, shifted past the null page, is the last cache page.  A larger pool is not a bigger cache here; it is
        # a page number the caches do not have.
        pages = state.block_table.shape[0] + 1
        pool_pages = -(-self.model_runner.max_total_num_tokens // PAGE_TOKENS)
        if pool_pages + CACHE_PAGE_OFFSET > pages:
            raise ValueError(
                f"slotted DeepSeek-V4.1 attention keeps the one-request compressed-cache geometry ({pages} pages), "
                f"but SGLang's token pool spans {pool_pages} pages; set --max-total-tokens to at most "
                f"{pages * PAGE_TOKENS} so the pool fits the context"
            )
        attentions = list((getattr(self, "_dsv41_attention", None) or {}).values())
        state.enable_slots(
            pool.shape[0], pages, NATIVE_WORK_TOKENS, attentions, self.model_runner.token_to_kv_pool.swa_size
        )
        # The hierarchical cache mirrors this state's pages to host memory (``dsv4/host_tier.py``).
        self.model_runner.token_to_kv_pool.hpu_dsv41_state = state
        logger.info(
            "DeepSeek-V4.1 Gaudi attention slots: %d requests, %d request-pool rows, %d shared cache pages",
            requests, pool.shape[0], pages,
        )

    def _publish_slots(self, forward_batch: ForwardBatch) -> None:
        """Hand the step's requests to the slotted state: their pool rows and their SGLang page tables."""
        state = self._dsv41_state
        mode = forward_batch.forward_mode
        if state is None or not state.slotted or mode.is_idle():
            return
        rows = forward_batch.batch_size
        # Everything this publish copies into the step's buffers (working rows, page tables, SWA slots) is ordered
        # behind the previous native step on the stream: another microbatch's step may still be reading them (479).
        # The last step's working rows go back to their requests before the step slots move; a request that stays
        # in its working row is left there.
        coming = forward_batch.req_pool_indices_cpu
        state.flush_rows(keep=None if coming is None else [int(v) for v in coming[:rows]])
        if mode.is_decode():
            state.step_rows = rows
        elif mode.is_extend() and not mode.is_mixed():
            if rows != 1:
                # The segment layout of a wider extend would be a trace-time constant of the compiled prefill
                # program (SERVING_PERFORMANCE.md 467-468); ``--prefill-max-requests 1`` keeps extends to one.
                raise ValueError(f"slotted DeepSeek-V4.1 attention extends one request at a time, not {rows}")
            state.step_rows = 0
        else:
            raise ValueError(f"slotted DeepSeek-V4.1 attention runs decode and extend batches, not {mode}")
        slots = forward_batch.req_pool_indices
        state.step_slots_host = [int(v) for v in forward_batch.req_pool_indices_cpu]
        last_slots = self.__dict__.get("_dsv41_last_step_slots")
        if last_slots != state.step_slots_host:
            state.step_slots[:rows].copy_(slots)
            self._dsv41_last_step_slots = list(state.step_slots_host)
        forward_batch.hpu_slot_state = state.step_state()
        # Outside the step the rows are addressed by pool row (the fingerprint, the handover); the step sets this.
        state.cursor["state"] = None
        # A request that just took its pool row starts from a clean state: the row's generation is SGLang's own
        # "a new request holds this row now".  Not the extend-time reset (which misses a request that arrives on a
        # step whose batch already holds others), and not "the row was absent last step" (which would wipe a running
        # request that was skipped a step) - SERVING_PERFORMANCE.md 466.
        generations = self.model_runner.req_to_token_pool.req_generation[
            torch.tensor(state.step_slots_host, dtype=torch.long)
        ].tolist()
        state.fresh_slots = set()
        if hpu_decode_pull_tracing():
            hpu_decode_pull_trace(
                f"publish mode={mode} rows={rows} slots={state.step_slots_host} generations={generations} "
                f"known={ {s_: state.slot_generation.get(s_) for s_ in state.step_slots_host} } "
                f"rids={[r[-6:] for r in (getattr(forward_batch, 'rids', None) or [])]}"
            )
        for slot, generation in zip(state.step_slots_host, generations):
            if state.slot_generation.get(slot) != generation:
                state.slot_generation[slot] = generation
                state.fresh_slots.add(slot)
                state.dirty_slots.add(slot)
                # The row's new request starts on its own bucket.  The packed mark (``_sticky_decode_bucket``) was
                # cleared on the extend-from-0 and import paths only, and the split's requests reached the step
                # without either clearing it: every request landing on a row that had once decoded beside a long one
                # ran the whole-context packed path - a slower step (72 against 100 tok/s at two streams) and, at two
                # rows, a different answer from its alone run past 512 visible rows (SERVING_PERFORMANCE.md 518).
                self._dsv41_packed_rows.discard(slot)
                for name in state.row_state:
                    state.state_of_slot(name, slot).zero_()
        logical = state.step_tables.shape[1]
        lens = forward_batch.seq_lens_cpu.tolist()
        if mode.is_decode():
            state.flip_step_swa_slots()
            forward_batch.hpu_step_swa_slots = state.step_swa_slots
        if mode.is_decode() and self._publish_slots_from_host(state, rows, lens, generations, logical):
            return
        # The device path: the step's tokens' SGLang SWA slots (for the SWA row store,
        # ``PagedCSA2Attention._store_swa_rows``) and the page tables, gathered from the pool.
        swa_slots = self.get_swa_out_cache_loc(forward_batch).to(torch.int64)
        if envs.SGLANG_HPU_DSV4_DEBUG_SWA_STORE.get():
            self._digest_pending_store()
            if not mode.is_decode():
                self._pending_store = (
                    forward_batch.out_cache_loc.to("cpu").tolist(), swa_slots.to("cpu").tolist(),
                    int(forward_batch.extend_prefix_lens_cpu[0]), state.step_slots_host[0],
                )
        if mode.is_decode():
            state.step_swa_slots[:rows].copy_(swa_slots)
        else:
            state.extend_swa_slots.zero_()
            state.extend_swa_slots[: swa_slots.numel()].copy_(swa_slots)
            # The chunk's prefix window (``extend_prefix_slots``): the SWA slots of the ``window - 1`` tokens before
            # its first token, in position order, slot 0 before the sequence start.  A cached prefix keeps one
            # sliding window of SWA slots, a running request its last window: both hold these.
            width = next(iter(self._dsv41_attention.values())).window - 1
            if mode.is_target_verify():
                # A verify carries no extend_prefix_lens_cpu; its seq_lens_cpu already counts its own tokens.
                start = int(forward_batch.seq_lens_cpu[0]) - swa_slots.numel()
            else:
                start = int(forward_batch.extend_prefix_lens_cpu[0]) if forward_batch.extend_prefix_lens_cpu is not None else 0
            count = min(start, width)
            state.extend_prefix_slots.zero_()
            if count:
                full = self.model_runner.req_to_token_pool.req_to_token[int(slots[0]), start - count : start]
                state.extend_prefix_slots[width - count : width].copy_(
                    self.token_to_kv_pool.translate_loc_from_full_to_swa(full).to(torch.int64)
                )
            if envs.SGLANG_HPU_DSV4_DEBUG_SWA_STORE.get():
                host = swa_slots.to("cpu").tolist()
                logger.info(
                    "dsv4 swa-store: extend prefix=%s tokens=%d slots[:4]=%s slots[-4:]=%s zeros=%d",
                    forward_batch.extend_prefix_lens_cpu, len(host), host[:4], host[-4:], host.count(0),
                )
        tokens = self.model_runner.req_to_token_pool.req_to_token.index_select(0, slots)
        pages = torch.div(tokens[:, : logical * PAGE_TOKENS : PAGE_TOKENS], PAGE_TOKENS, rounding_mode="floor")
        held = torch.arange(logical).unsqueeze(0) * PAGE_TOKENS < forward_batch.seq_lens_cpu.unsqueeze(1)
        held = held.to(slots.device, non_blocking=True)
        table = torch.where(held, pages + CACHE_PAGE_OFFSET, 0).to(torch.int32)
        state.step_tables[:rows].copy_(table)
        # The host keeps each row's pages for the decode steps to come (one synchronous read per device path).
        tables = self.__dict__.setdefault("_dsv41_host_tables", {})
        written = self.__dict__.setdefault("_dsv41_table_written", {})
        host_rows = table.to("cpu").tolist()
        for row, (slot, generation, length, host_row) in enumerate(
            zip(state.step_slots_host, generations, lens, host_rows)
        ):
            held_pages = -(-length // PAGE_TOKENS)
            tables[slot] = [generation, host_row[:held_pages], length]
            written[row] = (slot, generation, held_pages)

    def _publish_slots_from_host(self, state, rows: int, lens, generations, logical: int) -> bool:
        """A decode step's SWA slots and page tables from the host, when every row is known there: the decode-slot
        mirror (``decode_slots.allocate``) holds the token's full and SWA slots, and ``_dsv41_host_tables`` the
        row's pages.  False when any row is unknown (a first step after a handover import, a device-path
        allocation), and the caller takes the device path, which refreshes the host copy."""
        mirror = self.model_runner.req_to_token_pool.__dict__.get("_hpu_decode_slots") or {}
        tables = self.__dict__.setdefault("_dsv41_host_tables", {})
        written = self.__dict__.setdefault("_dsv41_table_written", {})
        swa_host = []
        updates = []
        for row, (slot, generation, length) in enumerate(zip(state.step_slots_host, generations, lens)):
            entry = mirror.get(slot)
            table = tables.get(slot)
            if (
                entry is None
                or entry[0] != generation
                or entry[1] != length - 1
                or table is None
                or table[0] != generation
                or table[2] != length - 1
            ):
                return False
            swa_host.append(int(entry[3]))
            pages = table[1]
            if (length - 1) % PAGE_TOKENS == 0:
                page = int(entry[2]) // PAGE_TOKENS + CACHE_PAGE_OFFSET
                if len(pages) != (length - 1) // PAGE_TOKENS:
                    return False
                pages.append(page)
            table[2] = length
            if written.get(row) != (slot, generation, len(pages)):
                updates.append((row, slot, generation, pages))
        # Pageable sources: under the eager pipeline the bridge makes a copy from pinned memory blocking
        # (``Pipeline_Or_Direct_Copy``), which waits out a step in flight; from pageable memory it snapshots the bytes
        # and queues the copy.
        ring = self.__dict__.get("_dsv41_swa_staging")
        if ring is None or ring[0].numel() < state.step_swa_slots.numel():
            ring = self._dsv41_swa_staging = [
                torch.empty(state.step_swa_slots.numel(), dtype=torch.int64) for _ in range(4)
            ]
        staging = ring.pop(0)
        ring.append(staging)
        staging[:rows].copy_(torch.tensor(swa_host, dtype=torch.int64))
        # Queued on the forward stream behind a running step, these copies would hold the card's DMA engine until the
        # step ends, and a step that waits for the host (the one-card expert exchange) deadlocks with that
        # (SERVING_PERFORMANCE.md, "the device deaths"); the exchange runs without overlap scheduling, so no step is
        # in flight here. A stream of their own was tried and shifted the gate's numbers (the forward stream's wait
        # on it is not to be trusted); not used.
        state.step_swa_slots[:rows].copy_(staging[:rows], non_blocking=True)
        if updates:
            table_ring = self.__dict__.get("_dsv41_table_staging")
            if table_ring is None or table_ring[0].shape[1] != logical:
                table_ring = self._dsv41_table_staging = [
                    torch.zeros((state.step_tables.shape[0], logical), dtype=torch.int32)
                    for _ in range(4)
                ]
            table_staging = table_ring.pop(0)
            table_ring.append(table_staging)
            arrays = table_staging.numpy()
            for row, slot, generation, pages in updates:
                arrays[row][:] = 0
                arrays[row][: len(pages)] = pages
                state.step_tables[row].copy_(table_staging[row], non_blocking=True)
                written[row] = (slot, generation, len(pages))
        return True

    def _load_slot_rows(self, forward_batch: ForwardBatch) -> None:
        """Gather the step's requests into the slotted state's working rows, after any reset of a new request."""
        state = self._dsv41_state
        if state is None or not state.slotted or forward_batch.forward_mode.is_idle():
            return
        state.load_rows(forward_batch.batch_size)

    def _maybe_dump_state(self, forward_batch: ForwardBatch) -> None:
        """``SGLANG_HPU_DSV4_DEBUG_STATE_FINGERPRINT``: append the state this step starts from, one JSON line.

        One line a forward with a digest per ``request_state_tensors`` name, taken after the step's rows are gathered
        (``_load_slot_rows``) and before the model runs.  Two runs' files - slots on and off, or two scripts - diffed
        by name and step name the tensor that drifts first, instead of another round of guesses
        (SERVING_PERFORMANCE.md 462).
        """
        state = self._dsv41_state
        if state is None or forward_batch.forward_mode.is_idle():
            return
        steps = getattr(self, "_dsv41_fingerprint_steps", 0)
        self._dsv41_fingerprint_steps = steps + 1
        # Every forward counts, not only the fingerprinted ones: the layer-output dump keys its lines by this.
        state.step_index = steps
        path = envs.SGLANG_HPU_DSV4_DEBUG_STATE_FINGERPRINT.get()
        if not path:
            return
        if "{rank}" in path:
            from sglang.srt.runtime_context import get_parallel

            parallel = get_parallel()
            path = path.replace("{rank}", f"pp{parallel.pp_rank}tp{parallel.tp_rank}")
        import json

        from sglang.srt.hardware_backend.hpu.dsv4.state import state_fingerprint

        seq_lens_cpu = forward_batch.seq_lens_cpu
        visible = (
            int(seq_lens_cpu.max().item())
            if seq_lens_cpu is not None and seq_lens_cpu.numel() > 0
            else 0
        )
        record = {
            "step": steps,
            "mode": str(forward_batch.forward_mode),
            "rows": forward_batch.batch_size,
            "visible": visible,
            "slotted": bool(state.slotted),
            "state": state_fingerprint(
                state,
                (getattr(self, "_dsv41_attention", None) or {}).values(),
                visible,
            ),
        }
        with open(path, "a") as handle:
            handle.write(json.dumps(record) + "\n")

    def shared_state(self) -> Dsv41SharedState:
        """Build the per-rank CSA2 state once."""
        if self._dsv41_state is None:
            self._dsv41_state = _dsv41_shared_state(
                config=self.dsv41_config,
                device=self.device,
                max_length=self.max_context_len,
                runtime_indexer=self._dsv41_runtime_indexer,
                decoded_kv_state=self._dsv41_decoded_kv_state,
                layers=_stage_layers(self.model_runner),
            )
        return self._dsv41_state

    def _adopt_preloaded_bindings(self) -> None:
        """Take the load-time pass's bindings, when one ran for this runner.

        ``preload_dsv41_attention`` binds before the KV pool is sized, so the
        pool is charged for the CSA2 state and the dequantized projections;
        this backend is built after the pool, so it adopts those bindings
        instead of allocating a second copy.  A backend asked for an optional
        profile the load-time pass did not bind leaves every layer to the lazy
        per-layer path rather than mixing the two.
        """
        preloaded = getattr(self.model_runner, _PRELOAD_ATTR, None)
        if preloaded is None:
            return
        if (preloaded.runtime_indexer, preloaded.decoded_kv_state) != (
            self._dsv41_runtime_indexer,
            self._dsv41_decoded_kv_state,
        ):
            logger.warning(
                "DeepSeek-V4.1 Gaudi load-time bindings were built for "
                "runtime_indexer=%s decoded_kv_state=%s, but this backend was "
                "asked for runtime_indexer=%s decoded_kv_state=%s; binding "
                "every layer lazily instead.",
                preloaded.runtime_indexer,
                preloaded.decoded_kv_state,
                self._dsv41_runtime_indexer,
                self._dsv41_decoded_kv_state,
            )
            return
        self._dsv41_state = preloaded.state
        self._dsv41_attention.update(preloaded.orchestrators)

    def dsv41_attention(self, module) -> PagedCSA2Attention:
        """Bind (once) the orchestrator for one model attention layer."""
        import os as _ao

        _ap = _ao.environ.get("SGLANG_HPU_DSV41_PROBE")

        def _am(_t):
            if _ap:
                print("DSV4_ACC " + _t, flush=True)

        layer_id = module.layer_id
        _am(
            "entry layer_id=%r known=%r type=%r"
            % (layer_id, sorted(self._dsv41_attention.keys()), type(module).__name__)
        )
        attention = self._dsv41_attention.get(layer_id)
        _am("after_get hit=%r" % (attention is not None))
        if attention is None:
            attention = _dsv41_attention_layer(
                module,
                config=self.dsv41_config,
                device=self.device,
                shared=self.shared_state(),
            )
            self._dsv41_attention[layer_id] = attention
            _am("after_bind")
            if self._dsv41_search_length is not None:
                attention.search_length = self._dsv41_search_length
                attention.bind_rotary()
            if layer_id == 0:
                logger.info(
                    "DeepSeek-V4.1 Gaudi attention bind: heads=%d groups=%d "
                    "index_heads=%d reduce=%s wo_b.reduce_results=%s",
                    attention.heads,
                    attention.groups,
                    attention.index_heads,
                    attention.reduce is not None,
                    bool(getattr(module.wo_b, "reduce_results", False)),
                )
        return attention

    def forward_dsv41_layer(
        self,
        module,
        hidden_states: torch.Tensor,
        positions: torch.Tensor,
        forward_batch: ForwardBatch,
    ) -> torch.Tensor:
        """Run one DeepSeek-V4.1 attention layer from its hidden row."""
        if forward_batch.forward_mode.is_idle():
            return torch.zeros_like(hidden_states)
        # A one-request verify (up to NATIVE_WORK_TOKENS tokens) runs as a short extend over its committed prefix: every
        # cache write is keyed by position, so the next verify overwrites a rejected token's rows before any read.
        if not forward_batch.forward_mode.is_extend_or_draft_extend_or_mixed() and not (
            forward_batch.forward_mode.is_decode() or forward_batch.forward_mode.is_target_verify()
        ):
            raise _missing_native(
                f"forward mode {forward_batch.forward_mode}",
                "the C1 extend/decode path",
            )
        attention = self.dsv41_attention(module)
        if hidden_states.shape[0] > 0 and self._dsv41_search_length is None:
            # No metadata init on this path: derive the bucket from the same
            # host mirror rather than reading ``positions`` back, and hand it
            # to the bound orchestrators (this branch is dead once metadata
            # init has run, so it stays out of a traced body).
            self._dsv41_search_length = self._search_length(forward_batch)
            self._publish_search_length()
            self._publish_visible(forward_batch)
        if self._dsv41_state is not None and self._dsv41_state.slotted:
            # The step's rows' state tensors, from the step's arguments: read inside the trace so the compiled step
            # takes them as inputs (``Dsv41SharedState.state_of``).
            self._dsv41_state.cursor["state"] = forward_batch.hpu_slot_state
        # **Called directly.** This used to hand a single-row decode to
        # `compiled_decode(attention)` -- a `torch.compile(..., backend="hpu_backend")`
        # program cached per (layer, search bucket) -- behind `SGLANG_HPU_DSV4_DECODE_GRAPH`.
        # That flag was off by default, so this is the path a default run already took.
        return attention.forward(hidden_states, positions)

    # ------------------------------------------------------------------
    # Standard backend entry points
    # ------------------------------------------------------------------

    def forward(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        layer: RadixAttention,
        forward_batch: ForwardBatch,
        save_kv_cache: bool = True,
        *,
        module=None,
        hidden_states: Optional[torch.Tensor] = None,
        positions: Optional[torch.Tensor] = None,
        **kwargs,
    ):
        """Dispatch the DSv4.1 layer hook, or fail closed on the generic path.

        The Gaudi path computes Q/KV, compression and selection from the layer's
        own hidden row, so the model passes ``module``/``hidden_states`` and the
        pre-projected ``q``/``k``/``v`` are unused.
        """
        if (
            module is not None
            and hidden_states is not None
            and positions is not None
            and save_kv_cache
        ):
            # The layer hook: compute Q/KV from the layer's own hidden row.  The
            # caller leaves save_kv_cache at its default (STEP_LATENCY_NOTES.md
            # 6.240-6.255).
            import os as _bo2

            if _bo2.environ.get("SGLANG_HPU_DSV41_PROBE"):
                print("DSV4_BRANCH layer_hook", flush=True)
            return self.forward_dsv41_layer(
                module, hidden_states, positions, forward_batch
            )
        if (
            module is not None
            and q is not None
            and k is not None
            and hidden_states is not None
            and positions is not None
            and not save_kv_cache
        ):
            # Pre-projected call.  The DSpark draft computes Q and KV itself - its KV
            # comes from the target's hidden states - so it cannot use the layer hook,
            # which would recompute both from ``hidden_states``
            # (STEP_LATENCY_NOTES.md 6.240-6.246).
            # Resolved through the lazy binder, not the preload's dict: that dict
            # is empty for these layers (STEP_LATENCY_NOTES.md 6.255), while
            # dsv41_attention(module) builds and caches the orchestrator on first
            # use from the module's own layer id and compress ratio.
            if module is not None:
                import os as _bo

                if _bo.environ.get("SGLANG_HPU_DSV41_PROBE"):
                    print(
                        "DSV4_BRANCH preprojected module=%r save_kv=%r"
                        % (type(module).__name__, save_kv_cache),
                        flush=True,
                    )
                _orchestrator = self.dsv41_attention(module)
                if _bo.environ.get("SGLANG_HPU_DSV41_PROBE"):
                    print(
                        "DSV4_BRANCH resolved=%r" % (type(_orchestrator).__name__,),
                        flush=True,
                    )
                return _orchestrator.forward_preprojected(
                    query=q,
                    kv=k,
                    value=hidden_states,
                    positions=positions,
                )
        raise _missing_native(
            "the generic pre-projected MLA forward pass",
            "the DeepSeek-V4.1 Gaudi layer hook (call forward_dsv41_layer with "
            "the attention module and its hidden row)",
        )

    def forward_decode(self, *args, **kwargs):
        return self.forward(*args, **kwargs)

    def forward_extend(self, *args, **kwargs):
        return self.forward(*args, **kwargs)

    # ------------------------------------------------------------------
    # Graph state (Gaudi graph replay is not enabled for V4.1 yet)
    # ------------------------------------------------------------------

    def init_cuda_graph_state(self, max_bs: int, max_num_tokens: int):
        raise _missing_native(
            "graph state initialization", "Gaudi graph replay support"
        )

    def get_cuda_graph_seq_len_fill_value(self):
        # DP attention's padding rows (an idle rank's whole decode step): one token in request row 0 at KV slot 0, the
        # pools' reserved padding targets, which no request is allocated.
        return 1
