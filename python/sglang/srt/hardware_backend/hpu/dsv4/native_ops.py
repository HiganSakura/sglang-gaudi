"""Register the DSV4 custom ops 1Cat's Python calls, implemented with stock torch.

1Cat's DSV4 Python reaches native code through two namespaces:

* ``torch.ops.vllm_gaudi.*`` — registered in *Python* by
  ``vllm_gaudi/distributed/tp2_fused_ar_norm.py`` but delegating to a native extension;
* ``torch.ops.custom_op.custom_deepseek_v41_*`` — Synapse kernels registered in C++.

Neither is available here.  What is available is the **contract**: op names, schemas and
observable semantics.  This module registers the ones the ported Python needs, implemented
with ordinary torch ops.

**This is a correctness port, not a performance port.**  The Synapse kernels exist to fuse
launches and use the MME; these versions do neither.  They are slower and they are right,
which is the trade that makes the rest of the port testable at all.  Every op says so in
its docstring rather than pretending equivalence.

**Op registration is idempotent** — importing this module twice does not redefine the
schemas, because a second ``define`` of the same name raises.  That matters in a worker
that reloads modules.

Semantics were read from the originals rather than guessed:

* ``prefill_bmm`` — output is ``{a.size(0), a.size(1), b.size(transpose_b ? 1 : 2)}`` with
  ``a.size(2) == b.size(transpose_b ? 2 : 1)``, so it is ``bmm(a, b^T)`` in FP32.
* ``reindex_compact`` — counts are **blocks, not key rows**, and `source_slots` carries the
  provenance a tie needs; the compacted values alone would destroy it.
* ``bf16_identity`` — an explicit BF16 boundary, deliberately a real op so a dtype
  conversion is visible in the graph rather than being folded away.
"""

from __future__ import annotations

import torch

from sglang.srt.hardware_backend.hpu.dsv4.native_bridge import get_bridge

__all__ = ["register_dsv41_ops", "OPS"]

_registered = False
# torch.library.Library must outlive the call that creates it: a local Library is
# garbage collected and takes its op definitions with it, leaving the namespace empty.
_LIBRARIES: list = []
OPS = (
    "vllm_gaudi::tp2_exchange_peer",
    "vllm_gaudi::tp2_exchange_peer_scheduled",
    "vllm_gaudi::pp_exchange_peer",
    "vllm_gaudi::pp_exchange_peer_graph",
    "vllm_gaudi::tp2_allreduce_plain",
    "vllm_gaudi::tp2_allreduce_residual_rms_norm_out",
    "custom_op::custom_deepseek_v41_bf16_identity_gaudi2",
    "custom_op::custom_deepseek_v41_prefill_bmm_f32_gaudi2",
    "custom_op::custom_deepseek_v41_reindex_compact_gaudi2",
)

# 1Cat dispatches these on HPU.  Registering under HPU keeps the Python's dispatch
# expectations intact where the backend exists; CUDA/CPU fall through to the composite
# implementation so the same code can be exercised off-device.


def _peer_exchange(which: str, partial: torch.Tensor) -> torch.Tensor:
    bridge = get_bridge()
    peer = torch.empty_like(partial)
    if which == "tp2":
        return bridge.tp2_exchange_peer_current_stream(None, partial, peer)
    return bridge.pp_exchange_peer_current_stream(None, partial, peer)


def _tp2_exchange_peer(partial: torch.Tensor) -> torch.Tensor:
    """Swap the partial with the paired TP rank; see native_bridge for the ordering."""
    return _peer_exchange("tp2", partial)


def _tp2_exchange_peer_scheduled(partial: torch.Tensor, ready_outputs) -> torch.Tensor:
    """Scheduled variant: ``ready_outputs`` traces dependencies, not the exchange."""
    return _peer_exchange("tp2", partial)


def _pp_exchange_peer(partial: torch.Tensor, peer: torch.Tensor) -> torch.Tensor:
    """Swap the partial with the paired PP rank into a caller-owned buffer."""
    return get_bridge().pp_exchange_peer_current_stream(None, partial, peer)


def _pp_exchange_peer_graph(partial: torch.Tensor) -> torch.Tensor:
    """Functional variant that owns its output and mutates no input."""
    return _peer_exchange("pp", partial)


def _tp2_allreduce_plain(partial: torch.Tensor) -> torch.Tensor:
    """Plain sum across the TP group, into a fresh output."""
    reduced = torch.empty_like(partial)
    return get_bridge().tp2_allreduce_plain_current_stream(None, partial, reduced)


def _tp2_allreduce_residual_rms_norm_out(
    partial, residual, weight, reduced, normalized, residual_out, inverse_rms, epsilon
):
    """Decomposed all-reduce + residual + RMSNorm; writes the four out-params."""
    get_bridge().allreduce_residual_rms_norm_current_stream(
        None, partial, residual, weight, reduced, normalized, residual_out,
        inverse_rms, float(epsilon),
    )


def _bf16_identity(x: torch.Tensor) -> torch.Tensor:
    """An explicit BF16 boundary, kept as a real op so the cast is not folded away."""
    return x.to(torch.bfloat16)


def _prefill_bmm_f32(a: torch.Tensor, b: torch.Tensor, transpose_b: bool) -> torch.Tensor:
    """``bmm(a, b^T)`` in FP32.

    The original is a Synapse BMM over ``[batch, m, k] x [batch, k, n]`` with an optional
    transposed ``b``.  ``torch.bmm`` expresses the same product; the FP32 output matches
    the original's declared dtype rather than accumulating in the input's.
    """
    rhs = b.transpose(1, 2) if transpose_b else b
    return torch.bmm(a.float(), rhs.float())


def _reindex_compact(candidates: torch.Tensor, positions: torch.Tensor, ratio: int):
    """Compact candidate block ids, preserving holes, duplicates and tie order.

    Mirrors ``reindex_compact.compact_reindex_reference``: counts are **blocks**, the last
    retained block may hold invisible rows, and ``source_slots`` carries the provenance a
    tie needs.  Vectorised over the batch rather than looped, but the same contract.
    """
    batch, columns = candidates.shape
    visible = torch.clamp((positions + 1) // ratio, min=0)
    # Rows at or below the 512-token direct-prefix threshold need no compaction.
    needs = visible > 512
    limit = (visible + 7) // 8
    slots = torch.arange(columns, device=candidates.device, dtype=torch.int32)
    valid = (candidates >= 0) & (candidates < limit.unsqueeze(1)) & needs.unsqueeze(1)
    order = valid.to(torch.int8).argsort(dim=1, descending=True, stable=True)
    counts = valid.sum(dim=1).to(positions.dtype)
    gather = order[:, :columns]
    compact = torch.where(
        slots.unsqueeze(0) < counts.unsqueeze(1),
        candidates.gather(1, gather),
        torch.full_like(candidates, -1),
    )
    source_slots = torch.where(
        slots.unsqueeze(0) < counts.unsqueeze(1),
        slots.unsqueeze(0).expand(batch, columns).gather(1, gather),
        torch.full_like(candidates, -1),
    )
    return compact, source_slots, counts


def _native_provided(names) -> set:
    """The subset of ``names`` the native extension registers, loading it first if needed.

    ``torch.library.Library.define`` raises on a name that already exists, and ``native.require_ops`` only checks that
    the name resolves - which a Python composite satisfies.  Together those meant the composite *shadowed* the native
    kernel for the prepared MXFP4 MoE, so Dynamo traced into a Python loop over experts instead of emitting one node
    (SERVING_PERFORMANCE.md 314).  Loading first and skipping what the extension owns keeps the kernel.
    """
    try:
        from sglang.srt.hardware_backend.hpu import native

        native.load()
    except Exception:  # pragma: no cover - a tree without the extension keeps every composite
        return set()
    return {name for name in names if hasattr(torch.ops.custom_op, name)}


class _Library(torch.library.Library):
    """A library that leaves alone any operator the native extension already registers.

    Every op in this module exists twice: as a native kernel in the Habana extension, and as a ``CompositeExplicitAutograd``
    Python body.  The Python body is a correctness fallback - for the routed experts it loops over all 384 experts and
    calls ``restore_expert_weight`` - so when the extension is present its kernel must win, otherwise Dynamo traces into
    the loop (``RuntimeError when making fake tensor call``) and the compiled path never runs (SERVING_PERFORMANCE.md 314).
    ``EagerDispatch``/duplicate-name errors are avoided by skipping both the ``define`` and its ``impl``.
    """

    def __init__(self, namespace, kind, *args, **kwargs):
        super().__init__(namespace, kind, *args, **kwargs)
        self._skipped_names = set()
        self._namespace = namespace

    def _native_owns(self, name: str) -> bool:
        namespace = getattr(torch.ops, self._namespace, None)
        return namespace is not None and hasattr(namespace, name)

    def define(self, schema, *args, **kwargs):
        name = schema.split("(", 1)[0].strip()
        if self._native_owns(name):
            self._skipped_names.add(name)
            return None
        return super().define(schema, *args, **kwargs)

    def impl(self, name, *args, **kwargs):
        if name in self._skipped_names or self._native_owns(name):
            return None
        return super().impl(name, *args, **kwargs)

    def _register_fake(self, *args, **kwargs):
        # The extension also ships the Meta kernels, so a second registration is refused outright.
        name = args[0] if args and isinstance(args[0], str) else None
        if name and self._native_owns(name):
            return None
        return super()._register_fake(*args, **kwargs)


def register_dsv41_ops() -> None:
    """Define and implement the DSV4 ops if they are not already registered."""
    global _registered
    if _registered:
        return

    # Load the extension first, so every ``define`` below can see what it already provides.
    try:
        from sglang.srt.hardware_backend.hpu import native

        native.load()
    except Exception:  # pragma: no cover - a tree without the extension keeps every composite
        pass
    # From here the module builds its libraries through ``_Library``, which skips anything the extension owns.
    torch.library.Library = _Library

    vllm = torch.library.Library("vllm_gaudi", "FRAGMENT")
    _LIBRARIES.append(vllm)
    for schema in _VLLM_GAUDI_SCHEMAS:
        vllm.define(schema)
    custom = torch.library.Library("custom_op", "FRAGMENT")
    _LIBRARIES.append(custom)
    custom.define("custom_deepseek_v41_bf16_identity_gaudi2(Tensor x) -> Tensor")
    custom.define(
        "custom_deepseek_v41_prefill_bmm_f32_gaudi2(Tensor a, Tensor b, bool transpose_b) -> Tensor"
    )
    custom.define(
        "custom_deepseek_v41_reindex_compact_gaudi2(Tensor candidates, Tensor positions, "
        "int ratio) -> (Tensor, Tensor, Tensor)"
    )
    custom.define(
        "custom_deepseek_v41_mxfp4_shared_linear_bf16_gaudi2(Tensor x, Tensor ids, "
        "Tensor active, Tensor q, Tensor s, Tensor lookup, bool normal=False) -> Tensor"
    )

    # Composite implementations run on every dispatch key, so the same code path is used
    # on HPU, CUDA and CPU.  There is no separate fast path to diverge from.
    for key in ("CompositeExplicitAutograd",):
        vllm.impl("tp2_exchange_peer", _tp2_exchange_peer, key)
        vllm.impl("tp2_exchange_peer_scheduled", _tp2_exchange_peer_scheduled, key)
        vllm.impl("pp_exchange_peer", _pp_exchange_peer, key)
        vllm.impl("pp_exchange_peer_graph", _pp_exchange_peer_graph, key)
        vllm.impl("tp2_allreduce_plain", _tp2_allreduce_plain, key)
        vllm.impl("tp2_allreduce_residual_rms_norm_out", _tp2_allreduce_residual_rms_norm_out, key)
        custom.impl("custom_deepseek_v41_bf16_identity_gaudi2", _bf16_identity, key)
        custom.impl("custom_deepseek_v41_prefill_bmm_f32_gaudi2", _prefill_bmm_f32, key)
        custom.impl("custom_deepseek_v41_reindex_compact_gaudi2", _reindex_compact, key)
        custom.impl(
            "custom_deepseek_v41_mxfp4_shared_linear_bf16_gaudi2",
            _mxfp4_shared_linear,
            key,
        )

    # Math/layout ops: defined once from the table above, so the schema and the
    # implementation cannot drift apart.
    math_lib = torch.library.Library("custom_op", "FRAGMENT")
    _LIBRARIES.append(math_lib)
    # Return annotations have to match what the implementations actually return.  This loop
    # declared `-> Tensor` for every entry, which was wrong for the six that return tuples and
    # surfaced as "Unable to cast (tensor(...), tensor(...)) to Tensor" at the first call - seven
    # test files.  The sets are shared with the _CACHE_SCHEMAS loop below.
    multi_returns = {
        "custom_deepseek_v41_route_pack_gaudi2": "(Tensor, Tensor, Tensor, Tensor)",
        "custom_deepseek_v4_sparse_attn_bf16_gaudi2": "(Tensor, Tensor, Tensor)",
        "custom_deepseek_v41_decoded_attn_bf16_gaudi2": "(Tensor, Tensor, Tensor)",
        "custom_deepseek_v41_decoded_attn_block_bf16_gaudi2": "(Tensor, Tensor, Tensor)",
        "custom_deepseek_v41_c1_indices_i32_gaudi2": "(Tensor, Tensor)",
        "custom_deepseek_v41_index_scores_gaudi2": "(Tensor, Tensor)",
        "custom_deepseek_v41_prefix_layout_r1_i32_gaudi2": "(Tensor, Tensor, Tensor)",
        "custom_deepseek_v41_prefix_layout_r2_i32_gaudi2": "(Tensor, Tensor, Tensor)",
        "custom_deepseek_v41_router_top6_gaudi2": "(Tensor, Tensor)",
        "custom_deepseek_v41_router_logits_top6_gaudi2": "(Tensor, Tensor)",
        "custom_deepseek_v41_ffn_norm_quant_gaudi2": "(Tensor, Tensor, Tensor)",
    }
    for name, args, _ in _EXTRA_SCHEMAS:
        returns = multi_returns.get(name, "Tensor")
        math_lib.define(f"{name}({args}) -> {returns}")
    for name, _, impl in _EXTRA_SCHEMAS:
        for key in ("CompositeExplicitAutograd",):
            math_lib.impl(name, impl, key)
    math_lib.define("custom_deepseek_v41_dynamic_quant_bf16_gaudi2(Tensor value) -> (Tensor, Tensor)")
    math_lib.impl("custom_deepseek_v41_dynamic_quant_bf16_gaudi2", _dynamic_quant, "CompositeExplicitAutograd")

    cache_lib = torch.library.Library("custom_op", "FRAGMENT")
    _LIBRARIES.append(cache_lib)
    for name, args, impl in _CACHE_SCHEMAS:
        returns = multi_returns.get(name, "Tensor")
        cache_lib.define(f"{name}({args}) -> {returns}")
        cache_lib.impl(name, impl, "CompositeExplicitAutograd")

    n256_lib = torch.library.Library("custom_op", "FRAGMENT")
    _LIBRARIES.append(n256_lib)
    n256_lib.define(
        "custom_deepseek_v41_expert_n256_bf16_gaudi2(Tensor ids, Tensor q16, "
        "Tensor s16, Tensor lookup, bool normal=False) -> Tensor"
    )
    n256_lib.impl(
        "custom_deepseek_v41_expert_n256_bf16_gaudi2",
        _expert_n256_bf16,
        "CompositeExplicitAutograd",
    )

    attn_lib = torch.library.Library("custom_op", "FRAGMENT")
    _LIBRARIES.append(attn_lib)
    attn_lib.define(
        "custom_deepseek_v41_paged_attention_bf16_gaudi2(Tensor q, Tensor swa, "
        "Tensor main, Tensor row_ids, Tensor indices, Tensor sink, Tensor scale) -> Tensor"
    )
    attn_lib.impl(
        "custom_deepseek_v41_paged_attention_bf16_gaudi2",
        _paged_attention_bf16,
        "CompositeExplicitAutograd",
    )

    red_lib = torch.library.Library("custom_op", "FRAGMENT")
    _LIBRARIES.append(red_lib)
    red_lib.define(
        "custom_deepseek_v41_index_reduce_gaudi2(Tensor dots, Tensor weights) -> Tensor"
    )
    red_lib.impl(
        "custom_deepseek_v41_index_reduce_gaudi2", _index_reduce, "CompositeExplicitAutograd"
    )

    route_lib = torch.library.Library("custom_op", "FRAGMENT")
    _LIBRARIES.append(route_lib)
    route_lib.define("custom_deepseek_v41_route_order_gaudi2(Tensor flat_ids) -> Tensor")
    route_lib.impl(
        "custom_deepseek_v41_route_order_gaudi2", _route_order, "CompositeExplicitAutograd"
    )
    route_lib.define(
        "custom_deepseek_v41_route_reduce_gaudi2(Tensor result, Tensor inverse) -> Tensor"
    )
    route_lib.impl(
        "custom_deepseek_v41_route_reduce_gaudi2", _route_reduce, "CompositeExplicitAutograd"
    )

    pre_lib = torch.library.Library("custom_op", "FRAGMENT")
    _LIBRARIES.append(pre_lib)
    pre_lib.define(
        "custom_deepseek_v41_prefill_mla_mme_gaudi2(Tensor q, Tensor cache, Tensor indices, "
        "Tensor sink, Tensor scale, Tensor lengths) -> Tensor"
    )
    pre_lib.impl(
        "custom_deepseek_v41_prefill_mla_mme_gaudi2", _prefill_mla_mme, "CompositeExplicitAutograd"
    )

    fuse_lib = torch.library.Library("custom_op", "FRAGMENT")
    _LIBRARIES.append(fuse_lib)
    fuse_lib.define(
        "custom_deepseek_v41_q_projection_rope_gaudi2(Tensor input, Tensor weight, "
        "Tensor channel_scale, Tensor position, Tensor table) -> Tensor"
    )
    fuse_lib.impl(
        "custom_deepseek_v41_q_projection_rope_gaudi2", _q_projection_rope, "CompositeExplicitAutograd"
    )
    fuse_lib.define(
        "custom_deepseek_v41_woa_fp8_gaudi2(Tensor input, Tensor weight, Tensor channel_scale) -> Tensor"
    )
    fuse_lib.impl("custom_deepseek_v41_woa_fp8_gaudi2", _woa_fp8, "CompositeExplicitAutograd")

    fp4_lib = torch.library.Library("custom_op", "FRAGMENT")
    _LIBRARIES.append(fp4_lib)
    for name, impl in (
        ("custom_deepseek_v41_fp4_pack_g16_bf16_gaudi2", _fp4_pack_g16),
        ("custom_deepseek_v41_fp4_pack_g32_bf16_gaudi2", _fp4_pack_g32),
    ):
        fp4_lib.define(f"{name}(Tensor value) -> Tensor")
        fp4_lib.impl(name, impl, "CompositeExplicitAutograd")

    # The "prefill" rope pair is the large-query variant of the same rotation.  1Cat
    # keeps it as a separate GUID because the eager large-query path rounds the two FP32
    # products separately while the small compiled path uses a different FMA boundary.
    # That is a kernel scheduling artifact, not different arithmetic, so both names share
    # one implementation here -- and the shared body already computes the two products
    # separately, which is the eager behaviour.
    pre_rope = torch.library.Library("custom_op", "FRAGMENT")
    _LIBRARIES.append(pre_rope)
    for name, impl in (
        ("custom_deepseek_v41_prefill_rope_bf16_gaudi2", _rope_forward),
        ("custom_deepseek_v41_prefill_rope_inverse_bf16_gaudi2", _rope_inverse),
    ):
        pre_rope.define(f"{name}(Tensor value, Tensor positions, Tensor phase) -> Tensor")
        pre_rope.impl(name, impl, "CompositeExplicitAutograd")

    moe_lib = torch.library.Library("custom_op", "FRAGMENT")
    _LIBRARIES.append(moe_lib)
    moe_lib.define(
        "custom_deepseek_v41_expert_n256_moe_bf16_gaudi2(Tensor x, Tensor ids, Tensor router, "
        "Tensor q13, Tensor q2, Tensor s13, Tensor s2, Tensor lookup, bool normal=False) -> Tensor"
    )
    moe_lib.impl(
        "custom_deepseek_v41_expert_n256_moe_bf16_gaudi2", _expert_n256_moe_bf16, "CompositeExplicitAutograd"
    )

    moe_fam = torch.library.Library("custom_op", "FRAGMENT")
    _LIBRARIES.append(moe_fam)
    moe_fam.define("custom_deepseek_v41_expert_n256_moe_fp8_gaudi2(Tensor x, Tensor ids, Tensor router, Tensor q13, Tensor q2, Tensor s13, Tensor s2, Tensor lookup, Tensor channel13, Tensor channel2, bool normal) -> Tensor")
    moe_fam.impl("custom_deepseek_v41_expert_n256_moe_fp8_gaudi2", _variant(True, False), "CompositeExplicitAutograd")
    moe_fam.define("custom_deepseek_v41_expert_n256_moe_fused_fp8_gaudi2(Tensor x, Tensor ids, Tensor router, Tensor q13, Tensor q2, Tensor s13, Tensor s2, Tensor lookup, Tensor channel13, Tensor channel2, bool normal) -> Tensor")
    moe_fam.impl("custom_deepseek_v41_expert_n256_moe_fused_fp8_gaudi2", _variant(True, False), "CompositeExplicitAutograd")
    moe_fam.define("custom_deepseek_v41_expert_n256_moe_fused_reduce_fp8_gaudi2(Tensor x, Tensor ids, Tensor router, Tensor q13, Tensor q2, Tensor s13, Tensor s2, Tensor lookup, Tensor channel13, Tensor channel2, bool normal) -> Tensor")
    moe_fam.impl("custom_deepseek_v41_expert_n256_moe_fused_reduce_fp8_gaudi2", _variant(True, False), "CompositeExplicitAutograd")
    moe_fam.define("custom_deepseek_v41_expert_n256_moe_horizontal_fp8_gaudi2(Tensor x, Tensor ids, Tensor router, Tensor q13, Tensor q2, Tensor s13, Tensor s2, Tensor lookup, Tensor channel13, Tensor channel2, bool normal) -> Tensor")
    moe_fam.impl("custom_deepseek_v41_expert_n256_moe_horizontal_fp8_gaudi2", _variant(True, False), "CompositeExplicitAutograd")
    moe_fam.define("custom_deepseek_v41_expert_n256_moe_horizontal_finalize_fp8_gaudi2(Tensor x, Tensor ids, Tensor router, Tensor q13, Tensor q2, Tensor s13, Tensor s2, Tensor lookup, Tensor channel13, Tensor channel2, bool normal) -> Tensor")
    moe_fam.impl("custom_deepseek_v41_expert_n256_moe_horizontal_finalize_fp8_gaudi2", _variant(True, False), "CompositeExplicitAutograd")
    moe_fam.define("custom_deepseek_v41_expert_n256_moe_horizontal_transpose_fp8_gaudi2(Tensor x, Tensor ids, Tensor router, Tensor q13, Tensor q2, Tensor s13, Tensor s2, Tensor lookup, Tensor channel13, Tensor channel2, bool normal) -> Tensor")
    moe_fam.impl("custom_deepseek_v41_expert_n256_moe_horizontal_transpose_fp8_gaudi2", _variant(True, False), "CompositeExplicitAutograd")
    moe_fam.define("custom_deepseek_v41_expert_n256_moe_direct_finalize_fp8_gaudi2(Tensor x, Tensor ids, Tensor router, Tensor q13, Tensor q2, Tensor s13, Tensor s2, Tensor lookup, Tensor channel13, Tensor channel2, bool normal) -> Tensor")
    moe_fam.impl("custom_deepseek_v41_expert_n256_moe_direct_finalize_fp8_gaudi2", _variant(True, False), "CompositeExplicitAutograd")
    moe_fam.define("custom_deepseek_v41_expert_n256_moe_direct_finalize_prefetch_w2_fp8_gaudi2(Tensor x, Tensor ids, Tensor router, Tensor q13, Tensor q2, Tensor s13, Tensor s2, Tensor lookup, Tensor channel13, Tensor channel2, bool normal) -> Tensor")
    moe_fam.impl("custom_deepseek_v41_expert_n256_moe_direct_finalize_prefetch_w2_fp8_gaudi2", _variant(True, False), "CompositeExplicitAutograd")
    moe_fam.define("custom_deepseek_v41_expert_n256_moe_batch_prefetch_w2_fp8_gaudi2(Tensor x, Tensor ids, Tensor router, Tensor q13, Tensor q2, Tensor s13, Tensor s2, Tensor lookup, Tensor channel13, Tensor channel2, bool normal) -> Tensor")
    moe_fam.impl("custom_deepseek_v41_expert_n256_moe_batch_prefetch_w2_fp8_gaudi2", _variant(True, False), "CompositeExplicitAutograd")
    moe_fam.define("custom_deepseek_v41_expert_n256_moe_prequant_fused_fp8_gaudi2(Tensor x, Tensor ids, Tensor router, Tensor q13, Tensor q2, Tensor s13, Tensor s2, Tensor lookup, Tensor channel13, Tensor channel2, Tensor quantized, Tensor activation_scale, bool normal) -> Tensor")
    moe_fam.impl("custom_deepseek_v41_expert_n256_moe_prequant_fused_fp8_gaudi2", _variant(True, True), "CompositeExplicitAutograd")
    moe_fam.define("custom_deepseek_v41_expert_n256_moe_prequant_fused_reduce_fp8_gaudi2(Tensor x, Tensor ids, Tensor router, Tensor q13, Tensor q2, Tensor s13, Tensor s2, Tensor lookup, Tensor channel13, Tensor channel2, Tensor quantized, Tensor activation_scale, bool normal) -> Tensor")
    moe_fam.impl("custom_deepseek_v41_expert_n256_moe_prequant_fused_reduce_fp8_gaudi2", _variant(True, True), "CompositeExplicitAutograd")
    moe_fam.define("custom_deepseek_v41_expert_n256_moe_prequant_horizontal_fp8_gaudi2(Tensor x, Tensor ids, Tensor router, Tensor q13, Tensor q2, Tensor s13, Tensor s2, Tensor lookup, Tensor channel13, Tensor channel2, Tensor quantized, Tensor activation_scale, bool normal) -> Tensor")
    moe_fam.impl("custom_deepseek_v41_expert_n256_moe_prequant_horizontal_fp8_gaudi2", _variant(True, True), "CompositeExplicitAutograd")

    ctl_lib = torch.library.Library("custom_op", "FRAGMENT")
    _LIBRARIES.append(ctl_lib)
    ctl_lib.define("custom_deepseek_v41_control_gemv_f32_gaudi2(Tensor input, Tensor weight) -> Tensor")
    ctl_lib.impl("custom_deepseek_v41_control_gemv_f32_gaudi2", _control_projection, "CompositeExplicitAutograd")
    ctl_lib.define("custom_deepseek_v41_control_batch4_f32_gaudi2(Tensor input, Tensor weight) -> Tensor")
    ctl_lib.impl("custom_deepseek_v41_control_batch4_f32_gaudi2", _control_projection, "CompositeExplicitAutograd")
    ctl_lib.define("custom_deepseek_v41_control_prefetch_f32_gaudi2(Tensor input, Tensor weight) -> Tensor")
    ctl_lib.impl("custom_deepseek_v41_control_prefetch_f32_gaudi2", _control_projection, "CompositeExplicitAutograd")

    bmla = torch.library.Library("custom_op", "FRAGMENT")
    _LIBRARIES.append(bmla)
    bmla.define("custom_deepseek_v41_batch_paged_mla_mme_gaudi2(Tensor q, Tensor swa, Tensor main, Tensor row_ids, Tensor indices, Tensor sink, Tensor scale, Tensor lengths) -> Tensor")
    bmla.impl("custom_deepseek_v41_batch_paged_mla_mme_gaudi2", _batch_mla_mme, "CompositeExplicitAutograd")
    bmla.define("custom_deepseek_v41_batch_packed_mla_mme_gaudi2(Tensor q, Tensor swa, Tensor main, Tensor row_ids, Tensor indices, Tensor sink, Tensor scale, Tensor lengths) -> Tensor")
    bmla.impl("custom_deepseek_v41_batch_packed_mla_mme_gaudi2", _batch_mla_mme, "CompositeExplicitAutograd")
    bmla.define("custom_deepseek_v41_batch_packed_sram_mla_mme_gaudi2(Tensor q, Tensor swa, Tensor main, Tensor row_ids, Tensor indices, Tensor sink, Tensor scale, Tensor lengths) -> Tensor")
    bmla.impl("custom_deepseek_v41_batch_packed_sram_mla_mme_gaudi2", _batch_mla_mme, "CompositeExplicitAutograd")
    bmla.define("custom_deepseek_v41_batch_packed_vector_mla_mme_gaudi2(Tensor q, Tensor swa, Tensor main, Tensor row_ids, Tensor indices, Tensor sink, Tensor scale, Tensor lengths) -> Tensor")
    bmla.impl("custom_deepseek_v41_batch_packed_vector_mla_mme_gaudi2", _batch_mla_mme, "CompositeExplicitAutograd")

    wr = torch.library.Library("custom_op", "FRAGMENT")
    _LIBRARIES.append(wr)
    wr.define("custom_deepseek_v41_fp4_cache_write_bf16_gaudi2(Tensor(a!) main, Tensor(b!) index, Tensor main_value, Tensor index_value, Tensor position) -> Tensor")
    wr.impl("custom_deepseek_v41_fp4_cache_write_bf16_gaudi2", _fp4_cache_write, "CompositeExplicitAutograd")
    wr.define("custom_deepseek_v41_fp4_decoded_write_bf16_gaudi2(Tensor(a!) main, Tensor(b!) index, Tensor main_value, Tensor index_value, Tensor position, Tensor(c!) decoded) -> Tensor")
    wr.impl("custom_deepseek_v41_fp4_decoded_write_bf16_gaudi2", _fp4_decoded_write, "CompositeExplicitAutograd")
    wr.define("custom_deepseek_v41_fp4_paged_decoded_write_bf16_gaudi2(Tensor(a!) main, Tensor(b!) index, Tensor main_value, Tensor index_value, Tensor packed_position, Tensor decoded_position, Tensor(c!) decoded) -> Tensor")
    wr.impl("custom_deepseek_v41_fp4_paged_decoded_write_bf16_gaudi2", _fp4_paged_decoded_write, "CompositeExplicitAutograd")

    gnf = torch.library.Library("custom_op", "FRAGMENT")
    _LIBRARIES.append(gnf)
    gnf.define(
        "custom_deepseek_v41_grouped_n256_fp8_gaudi2(Tensor x, Tensor sx, Tensor ids, "
        "Tensor route, Tensor q13, Tensor q2, Tensor s13, Tensor s2, Tensor lookup, "
        "Tensor channel13, Tensor channel2) -> Tensor"
    )
    gnf.impl("custom_deepseek_v41_grouped_n256_fp8_gaudi2", _grouped_n256_fp8, "CompositeExplicitAutograd")

    srow = torch.library.Library("custom_op", "FRAGMENT")
    _LIBRARIES.append(srow)
    srow.define("custom_deepseek_v41_state_rows_write_gaudi2(Tensor(a!) cache, Tensor value, Tensor rows) -> Tensor")
    srow.impl("custom_deepseek_v41_state_rows_write_gaudi2", _state_rows_write, "CompositeExplicitAutograd")
    srow.define("custom_deepseek_v41_state_rows_ordered_gaudi2(Tensor cache, Tensor value, Tensor rows) -> Tensor")
    srow.impl("custom_deepseek_v41_state_rows_ordered_gaudi2", _state_rows_ordered, "CompositeExplicitAutograd")
    srow.define("custom_deepseek_v41_state_rows_read_gaudi2(Tensor cache, Tensor rows, Tensor completion) -> Tensor")
    srow.impl("custom_deepseek_v41_state_rows_read_gaudi2", _state_rows_read, "CompositeExplicitAutograd")

    fcn = torch.library.Library("custom_op", "FRAGMENT")
    _LIBRARIES.append(fcn)
    fcn.define("custom_deepseek_v41_final_collapse_norm_bf16_gaudi2(Tensor residual, Tensor pre_mix, Tensor weight, float epsilon) -> Tensor")
    fcn.impl("custom_deepseek_v41_final_collapse_norm_bf16_gaudi2", _final_collapse_norm, "CompositeExplicitAutograd")

    cb = torch.library.Library("custom_op", "FRAGMENT")
    _LIBRARIES.append(cb)
    cb.define("custom_deepseek_v41_compressor_batch_bf16_gaudi2(Tensor(a!) kv_history, Tensor(b!) score_history, Tensor kv, Tensor score, Tensor position, Tensor slots) -> Tensor")
    cb.impl("custom_deepseek_v41_compressor_batch_bf16_gaudi2", _compressor_batch_bf16, "CompositeExplicitAutograd")

    cg = torch.library.Library("custom_op", "FRAGMENT")
    _LIBRARIES.append(cg)
    cg.define("custom_deepseek_v41_candidate_gather_f32_gaudi2(Tensor common, Tensor blocks, Tensor positions, int ratio) -> (Tensor, Tensor)")
    cg.impl("custom_deepseek_v41_candidate_gather_f32_gaudi2", _candidate_gather_f32, "CompositeExplicitAutograd")

    cbg = torch.library.Library("custom_op", "FRAGMENT")
    _LIBRARIES.append(cbg)
    cbg.define("custom_deepseek_v41_compressor_batch_gather_f32_gaudi2(Tensor(a!) kv_history, Tensor(b!) score_history, Tensor kv, Tensor score, Tensor position, Tensor slots) -> Tensor")
    cbg.impl("custom_deepseek_v41_compressor_batch_gather_f32_gaudi2", _compressor_batch_gather_f32, "CompositeExplicitAutograd")

    rt = torch.library.Library("custom_op", "FRAGMENT")
    _LIBRARIES.append(rt)
    rt.define("custom_deepseek_v41_fp4_roundtrip_g32_bf16_gaudi2(Tensor value) -> Tensor")
    rt.impl("custom_deepseek_v41_fp4_roundtrip_g32_bf16_gaudi2", _fp4_roundtrip_g32, "CompositeExplicitAutograd")

    mhc = torch.library.Library("custom_op", "FRAGMENT")
    _LIBRARIES.append(mhc)
    mhc.define("custom_deepseek_v41_prefill_mhc_collapse_gaudi2(Tensor residual, Tensor previous_pre) -> Tensor")
    mhc.impl("custom_deepseek_v41_prefill_mhc_collapse_gaudi2", _prefill_mhc_collapse, "CompositeExplicitAutograd")

    pmd = torch.library.Library("custom_op", "FRAGMENT")
    _LIBRARIES.append(pmd)
    pmd.define("custom_deepseek_v41_prefill_main_decode_gaudi2(Tensor packed, Tensor table, Tensor logical, int ratio) -> Tensor")
    pmd.impl("custom_deepseek_v41_prefill_main_decode_gaudi2", _prefill_main_decode, "CompositeExplicitAutograd")

    mhp = torch.library.Library("custom_op", "FRAGMENT")
    _LIBRARIES.append(mhp)
    mhp.define("custom_deepseek_v41_prefill_mhc_post_gaudi2(Tensor value, Tensor residual, Tensor post, Tensor comb) -> Tensor")
    mhp.impl("custom_deepseek_v41_prefill_mhc_post_gaudi2", _prefill_mhc_post, "CompositeExplicitAutograd")

    padv = torch.library.Library("custom_op", "FRAGMENT")
    _LIBRARIES.append(padv)
    padv.define("custom_deepseek_v41_paged_attention_lengths_bf16_gaudi2(Tensor q, Tensor swa, Tensor main, Tensor row_ids, Tensor indices, Tensor sink, Tensor scale, Tensor lengths) -> Tensor")
    padv.impl("custom_deepseek_v41_paged_attention_lengths_bf16_gaudi2", _batch_mla_mme, "CompositeExplicitAutograd")
    padv.define("custom_deepseek_v41_paged_attention_sram_bf16_gaudi2(Tensor q, Tensor swa, Tensor main, Tensor row_ids, Tensor indices, Tensor sink, Tensor scale, Tensor lengths) -> Tensor")
    padv.impl("custom_deepseek_v41_paged_attention_sram_bf16_gaudi2", _batch_mla_mme, "CompositeExplicitAutograd")
    padv.define("custom_deepseek_v41_paged_attention_head_vector_bf16_gaudi2(Tensor q, Tensor swa, Tensor main, Tensor row_ids, Tensor indices, Tensor sink, Tensor scale, Tensor lengths) -> Tensor")
    padv.impl("custom_deepseek_v41_paged_attention_head_vector_bf16_gaudi2", _batch_mla_mme, "CompositeExplicitAutograd")
    padv.define("custom_deepseek_v41_paged_attention_packed_exp_bf16_gaudi2(Tensor q, Tensor swa, Tensor main, Tensor row_ids, Tensor indices, Tensor sink, Tensor scale, Tensor lengths) -> Tensor")
    padv.impl("custom_deepseek_v41_paged_attention_packed_exp_bf16_gaudi2", _batch_mla_mme, "CompositeExplicitAutograd")
    padv.define("custom_deepseek_v41_paged_attention_vector_scales_bf16_gaudi2(Tensor q, Tensor swa, Tensor main, Tensor row_ids, Tensor indices, Tensor sink, Tensor scale, Tensor lengths) -> Tensor")
    padv.impl("custom_deepseek_v41_paged_attention_vector_scales_bf16_gaudi2", _batch_mla_mme, "CompositeExplicitAutograd")

    pk = torch.library.Library("custom_op", "FRAGMENT")
    _LIBRARIES.append(pk)
    pk.define("custom_deepseek_v41_packed_attention_bf16_gaudi2(Tensor q, Tensor swa, Tensor main, Tensor indices, Tensor sink, Tensor scale) -> Tensor")
    pk.impl("custom_deepseek_v41_packed_attention_bf16_gaudi2", _packed_attention_plain, "CompositeExplicitAutograd")
    pk.define("custom_deepseek_v41_packed_attention_bf16_lengths_gaudi2(Tensor q, Tensor swa, Tensor main, Tensor indices, Tensor sink, Tensor scale, Tensor lengths) -> Tensor")
    pk.impl("custom_deepseek_v41_packed_attention_bf16_lengths_gaudi2", _packed_attention_lengths, "CompositeExplicitAutograd")
    pk.define("custom_deepseek_v41_packed_attention_bf16_ordered_lengths_gaudi2(Tensor q, Tensor swa, Tensor main, Tensor indices, Tensor sink, Tensor scale, Tensor lengths, Tensor completion, bool valid_only=False, bool vector=False, bool paired_exp=False, bool head_pair=False) -> Tensor")
    pk.impl("custom_deepseek_v41_packed_attention_bf16_ordered_lengths_gaudi2", _packed_attention_ordered_lengths, "CompositeExplicitAutograd")
    pk.define("custom_deepseek_v41_packed_attention_bf16_ordered_cache_lengths_gaudi2(Tensor q, Tensor swa, Tensor main, Tensor indices, Tensor sink, Tensor scale, Tensor lengths, Tensor completion, Tensor compressed_completion, bool valid_only=False, bool vector=False, bool paired_exp=False, bool head_pair=False) -> Tensor")
    pk.impl("custom_deepseek_v41_packed_attention_bf16_ordered_cache_lengths_gaudi2", _packed_attention_ordered_cache_lengths, "CompositeExplicitAutograd")

    mhg = torch.library.Library("custom_op", "FRAGMENT")
    _LIBRARIES.append(mhg)
    mhg.define("custom_deepseek_v41_mhc_gates_f32_gaudi2(Tensor projection, Tensor rrms, Tensor scale, Tensor base) -> Tensor")
    mhg.impl("custom_deepseek_v41_mhc_gates_f32_gaudi2", _mhc_gates_f32, "CompositeExplicitAutograd")

    mx = torch.library.Library("custom_op", "FRAGMENT")
    _LIBRARIES.append(mx)
    # The routed-expert operators are the hot path: if the extension has them, its compiled kernel must win over the
    # composite Python body below, which loops over every expert.
    _native_moe = _native_provided(
        (
            "custom_deepseek_v41_mxfp4_prepared_moe_bf16_gaudi2",
            "custom_deepseek_v41_mxfp4_k128_moe_bf16_gaudi2",
            "custom_deepseek_v41_mxfp4_n512_moe_bf16_gaudi2",
        )
    )
    if "custom_deepseek_v41_mxfp4_prepared_moe_bf16_gaudi2" not in _native_moe:
        mx.define("custom_deepseek_v41_mxfp4_prepared_moe_bf16_gaudi2(Tensor x, Tensor ids, Tensor router, Tensor q13, Tensor q2, Tensor s13, Tensor s2, Tensor lookup, bool normal=False) -> Tensor")
        mx.impl("custom_deepseek_v41_mxfp4_prepared_moe_bf16_gaudi2", _mxfp4_moe_bf16, "CompositeExplicitAutograd")
    if "custom_deepseek_v41_mxfp4_k128_moe_bf16_gaudi2" not in _native_moe:
        mx.define("custom_deepseek_v41_mxfp4_k128_moe_bf16_gaudi2(Tensor x, Tensor ids, Tensor router, Tensor q13, Tensor q2, Tensor s13, Tensor s2, Tensor lookup, bool normal=False) -> Tensor")
        mx.impl("custom_deepseek_v41_mxfp4_k128_moe_bf16_gaudi2", _mxfp4_moe_bf16, "CompositeExplicitAutograd")
    if "custom_deepseek_v41_mxfp4_n512_moe_bf16_gaudi2" not in _native_moe:
        mx.define("custom_deepseek_v41_mxfp4_n512_moe_bf16_gaudi2(Tensor x, Tensor ids, Tensor router, Tensor q13, Tensor q2, Tensor s13, Tensor s2, Tensor lookup, bool normal=False) -> Tensor")
        mx.impl("custom_deepseek_v41_mxfp4_n512_moe_bf16_gaudi2", _mxfp4_moe_bf16, "CompositeExplicitAutograd")

    idx = torch.library.Library("custom_op", "FRAGMENT")
    _LIBRARIES.append(idx)
    idx.define("custom_deepseek_v41_index_reduce_bf16_gaudi2(Tensor raw_scores, Tensor weights, Tensor positions, int ratio) -> Tensor")
    idx.impl("custom_deepseek_v41_index_reduce_bf16_gaudi2", _index_reduce_bf16, "CompositeExplicitAutograd")
    idx.define("custom_deepseek_v41_prefill_index_scores_gaudi2(Tensor query, Tensor weights, Tensor keys, Tensor positions, Tensor rows, int ratio) -> Tensor")
    idx.impl("custom_deepseek_v41_prefill_index_scores_gaudi2", _prefill_index_scores, "CompositeExplicitAutograd")

    ifc = torch.library.Library("custom_op", "FRAGMENT")
    _LIBRARIES.append(ifc)
    ifc.define("custom_deepseek_v41_mxfp4_indexed_fc1_bf16_gaudi2(Tensor value, Tensor ids, Tensor q13, Tensor s13, Tensor lookup, bool normal=False) -> Tensor")
    ifc.impl("custom_deepseek_v41_mxfp4_indexed_fc1_bf16_gaudi2", _indexed_fc1, "CompositeExplicitAutograd")
    ifc.define("custom_deepseek_v41_mxfp4_indexed_fc2_bf16_gaudi2(Tensor value, Tensor ids, Tensor q2, Tensor s2, Tensor lookup, bool normal=False) -> Tensor")
    ifc.impl("custom_deepseek_v41_mxfp4_indexed_fc2_bf16_gaudi2", _indexed_fc2, "CompositeExplicitAutograd")

    kvr = torch.library.Library("custom_op", "FRAGMENT")
    _LIBRARIES.append(kvr)
    kvr.define("custom_deepseek_v41_kv_norm_rope_bf16_gaudi2(Tensor input, Tensor weight, Tensor positions, Tensor phase, float epsilon) -> Tensor")
    kvr.impl("custom_deepseek_v41_kv_norm_rope_bf16_gaudi2", _kv_norm_rope_bf16, "CompositeExplicitAutograd")

    pwb = torch.library.Library("custom_op", "FRAGMENT")
    _LIBRARIES.append(pwb)
    pwb.define("custom_deepseek_v41_prefill_weight_bf16_gaudi2(Tensor ids, Tensor q16, Tensor s16, Tensor lookup, bool normal=False, bool discard_empty=False) -> Tensor")
    pwb.impl("custom_deepseek_v41_prefill_weight_bf16_gaudi2", _prefill_weight_bf16, "CompositeExplicitAutograd")

    swa = torch.library.Library("custom_op", "FRAGMENT")
    _LIBRARIES.append(swa)
    swa.define("custom_deepseek_v41_swa_pack_bf16_gaudi2(Tensor value) -> Tensor")
    swa.impl("custom_deepseek_v41_swa_pack_bf16_gaudi2", _swa_pack, "CompositeExplicitAutograd")
    swa.define("custom_deepseek_v41_swa_pack_write_bf16_gaudi2(Tensor(a!) cache, Tensor value, Tensor position) -> Tensor")
    swa.impl("custom_deepseek_v41_swa_pack_write_bf16_gaudi2", _swa_pack_write, "CompositeExplicitAutograd")
    swa.define("custom_deepseek_v41_swa_pack_write_ordered_bf16_gaudi2(Tensor cache, Tensor value, Tensor position) -> Tensor")
    swa.impl("custom_deepseek_v41_swa_pack_write_ordered_bf16_gaudi2", _swa_pack_write_ordered, "CompositeExplicitAutograd")
    swa.define("custom_deepseek_v41_swa_decoded_write_bf16_gaudi2(Tensor(a!) cache, Tensor value, Tensor position, Tensor(b!) decoded, int offset) -> Tensor")
    swa.impl("custom_deepseek_v41_swa_decoded_write_bf16_gaudi2", _swa_decoded_write, "CompositeExplicitAutograd")
    swa.define("custom_deepseek_v41_swa_decoded_ordered_bf16_gaudi2(Tensor cache, Tensor value, Tensor position, Tensor decoded, int offset) -> Tensor")
    swa.impl("custom_deepseek_v41_swa_decoded_ordered_bf16_gaudi2", _swa_decoded_ordered, "CompositeExplicitAutograd")
    swa.define("custom_deepseek_v41_swa_paged_decoded_write_bf16_gaudi2(Tensor(a!) cache, Tensor value, Tensor packed_position, Tensor decoded_position, Tensor(b!) decoded, int offset) -> Tensor")
    swa.impl("custom_deepseek_v41_swa_paged_decoded_write_bf16_gaudi2", _swa_paged_decoded_write, "CompositeExplicitAutograd")
    swa.define("custom_deepseek_v41_swa_paged_decoded_ordered_bf16_gaudi2(Tensor cache, Tensor value, Tensor packed_position, Tensor decoded_position, Tensor decoded, int offset) -> Tensor")
    swa.impl("custom_deepseek_v41_swa_paged_decoded_ordered_bf16_gaudi2", _swa_paged_decoded_ordered, "CompositeExplicitAutograd")

    # --- Dispatch key ------------------------------------------------------------
#
# Every op here is registered for `CompositeExplicitAutograd`.  1Cat registers each op three
# times in C++ -- TORCH_LIBRARY_IMPL(custom_op, HPU, ...) and (custom_op, Meta, ...) plus the
# schema-level m.def -- because a C++ kernel has to say which backend it belongs to.
#
# A Python-implemented op does not.  `CompositeExplicitAutograd` is the dispatch key for an op
# whose body is written in terms of other ATen ops, so it is selected for every backend the
# body itself can run on, HPU included.  Registering an explicit "HPU" implementation in
# Python would be redundant *and* fragile: torch.library.Library(..., "IMPL", "HPU") requires
# the HPU dispatch key to exist at import time, and when it does exist this catch-all already
# covers it, so the second registration would only shadow the first.
#
# The requirement "the op dispatch mode must be HPU if available" is therefore met by the
# catch-all applying to HPU tensors, not by naming HPU.  What would NOT be met is registering
# only for CPU -- which is why every impl below names CompositeExplicitAutograd explicitly
    # Quant round trips: the SWA codec, not a floating-point quantiser, despite the name.
    qrt = torch.library.Library("custom_op", "FRAGMENT")
    _LIBRARIES.append(qrt)
    qrt.define("custom_deepseek_v41_quant_roundtrip_bf16_gaudi2(Tensor input) -> Tensor")
    qrt.impl("custom_deepseek_v41_quant_roundtrip_bf16_gaudi2", _quant_roundtrip_bf16,
             "CompositeExplicitAutograd")
    qrt.define("custom_deepseek_v41_quant_roundtrip_wide_bf16_gaudi2(Tensor input) -> Tensor")
    qrt.impl("custom_deepseek_v41_quant_roundtrip_wide_bf16_gaudi2", _quant_roundtrip_bf16,
             "CompositeExplicitAutograd")

# Fake kernels let torch.compile and fake-tensor tracing see the right shapes.
    vllm._register_fake("tp2_exchange_peer", lambda p: torch.empty_like(p))
    vllm._register_fake("tp2_exchange_peer_scheduled", lambda p, r: torch.empty_like(p))
    vllm._register_fake("pp_exchange_peer", lambda p, peer: peer)
    vllm._register_fake("pp_exchange_peer_graph", lambda p: torch.empty_like(p))
    vllm._register_fake("tp2_allreduce_plain", lambda p: torch.empty_like(p))
    custom._register_fake("custom_deepseek_v41_bf16_identity_gaudi2", lambda x: x.to(torch.bfloat16))
    custom._register_fake(
        "custom_deepseek_v41_prefill_bmm_f32_gaudi2",
        lambda a, b, t: a.new_empty(
            (a.size(0), a.size(1), b.size(1) if t else b.size(2)), dtype=torch.float32
        ),
    )
    custom._register_fake(
        "custom_deepseek_v41_reindex_compact_gaudi2",
        lambda c, p, r: (c.clone(), c.clone(), p.clone()),
    )
    custom._register_fake(
        "custom_deepseek_v41_mxfp4_shared_linear_bf16_gaudi2",
        lambda x, i, a, q, s, l, normal=False: x.new_empty(
            (i.numel(), x.size(1), q.size(1) * 128), dtype=torch.bfloat16
        ),
    )

    _registered = True
    from sglang.srt.hardware_backend.hpu.dsv4 import rms_norm as hpu_rms_norm

    if hpu_rms_norm.enabled():
        # The norm forward is installed with the ops it uses, before any forward (SERVING_PERFORMANCE.md 513).
        hpu_rms_norm.install()


def _mxfp4_shared_linear(
    x: torch.Tensor,
    ids: torch.Tensor,
    active: torch.Tensor,
    q: torch.Tensor,
    s: torch.Tensor,
    lookup: torch.Tensor,
    normal: bool = False,
) -> torch.Tensor:
    """Gathered MXFP4 expert linear: ``out[r, t] = x[t] @ W[ids[r]].T`` in BF16.

    ``q``/``s`` are the prepared Gaudi lane layout, so each expert's weight is first
    inverted by :func:`mxfp4.restore_expert_weight`.  **That decode is the slow part and
    it is re-done per call** — the Synapse kernel keeps the weights resident in the lane
    layout and never materialises them.  This is therefore the one op here whose cost is
    asymptotically worse than the original, not merely a constant factor: correctness
    first, and it is stated rather than hidden.

    ``lookup`` is the 128-value MXFP4 byte table.  It is accepted and validated for
    contract compatibility but unused, because the table's float values are already
    embedded in :data:`mxfp4.E2M1_VALUES` — reading weights through a byte-lookup would
    reproduce the encoding, not the arithmetic.

    Only ``active`` routes are computed; the original leaves inactive outputs
    unspecified internal storage, and so does this.
    """
    import numpy as np

    from sglang.srt.hardware_backend.hpu.dsv4.mxfp4 import restore_expert_weight

    if x.dtype != torch.bfloat16 or x.dim() != 3:
        raise ValueError("V4.1 shared expert input must be BF16 [batch, tokens, K]")
    if ids.dim() != 2 or ids.numel() == 0 or ids.numel() > 36:
        raise ValueError("V4.1 shared expert expects [1, tokens*6] route ids")
    if active.shape != ids.shape:
        raise ValueError("active mask must match the route ids")
    if lookup.numel() != 128:
        raise ValueError("V4.1 requires the exact 128-value MXFP4 lookup table")
    routes, tokens, k = ids.numel(), x.size(1), x.size(2)
    n = q.size(1) * 128
    out = torch.zeros((routes, tokens, n), dtype=torch.bfloat16, device=x.device)

    weights: dict[int, torch.Tensor] = {}
    for route in range(routes):
        if int(active.reshape(-1)[route]) == 0:
            continue
        expert = int(ids.reshape(-1)[route])
        if not 0 <= expert < q.size(0):
            raise ValueError(f"route {route} names expert {expert} outside {q.size(0)}")
        cached = weights.get(expert)
        if cached is None:
            decoded = restore_expert_weight(
                q[expert].cpu().numpy(), s[expert].cpu().numpy()
            )
            cached = torch.from_numpy(np.ascontiguousarray(decoded)).to(
                device=x.device, dtype=torch.bfloat16
            )
            weights[expert] = cached
        source = x[0] if x.size(0) == 1 else x[route]
        out[route] = (source.to(torch.float32) @ cached.to(torch.float32).T).to(
            torch.bfloat16
        )
    return out


# ---------------------------------------------------------------------------
# Math and layout ops.
#
# Where 1Cat ships a Python reference alongside the kernel, the reference is the
# specification and is ported verbatim -- rope below is `_apply_rope_torch` from
# deepseek_v41_math.py, so equivalence is by construction rather than by reading the
# Synapse graph.
# ---------------------------------------------------------------------------


def _rope_bf16(value: torch.Tensor, positions: torch.Tensor, phase: torch.Tensor, inverse: bool = False):
    """Rotary embedding over the trailing ``2 * phase.shape[-2]`` channels.

    Verbatim from 1Cat's ``_apply_rope_torch``: the rotation applies only to the trailing
    ``width`` channels and the prefix is carried through untouched, pairs are rotated in
    the complex plane, and the result is narrowed back to the input dtype.  ``inverse``
    negates the sine, which is the transpose of the rotation rather than a reciprocal.
    """
    # The op receives the table flattened to [rows, 64]; the reference works on
    # [rows, 32, 2].  Reshaping here is the only difference from `_apply_rope_torch`.
    phase = phase.reshape(phase.shape[0], -1, 2)
    width = phase.shape[-2] * 2
    pairs = value[..., -width:].float().unflatten(-1, (-1, 2))
    selected = phase.index_select(0, positions.long())
    if value.ndim == 3:
        selected = selected.unsqueeze(1)
    real, imag = pairs[..., 0], pairs[..., 1]
    cosine, sine = selected[..., 0], selected[..., 1]
    if inverse:
        sine = -sine
    rotated = torch.stack((real * cosine - imag * sine, real * sine + imag * cosine), -1)
    return torch.cat((value[..., :-width], rotated.flatten(-2).to(value.dtype)), dim=-1)












def _dynamic_quant(value: torch.Tensor):
    """Per-row power-of-two FP8 quantization; returns the bytes and their scales.

    The scale is the **minimum covering power of two** rather than a division by the
    maximum, so the scaled magnitude never exceeds the E4M3 range and the reciprocal is
    exact.  ``woa_fp8.covering_scale`` already implements that choice without a rounded
    ``log2``, and is reused here rather than re-derived.

    Returns ``(quantized, scales)`` in the layout the callers expect: the quantized tensor
    keeps the input dtype so a caller can ``.view(torch.uint8)`` it, and each scale is a
    FP32 scalar per row.
    """
    import numpy as np

    from sglang.srt.hardware_backend.hpu.dsv4.woa_fp8 import covering_scale, encode_gaudi2

    rows = value.reshape(-1, value.shape[-1]).float().cpu().numpy()
    maxima = np.abs(rows).max(axis=1, keepdims=True).astype(np.float32)
    scales = covering_scale(maxima)
    scaled = rows / scales
    codes = encode_gaudi2(scaled)
    # FP8 is one byte per element, and 1Cat's callers do ``quant.view(torch.uint8)`` on the
    # result, so the op returns an actual FP8 tensor rather than the input dtype.
    quantized = torch.from_numpy(np.ascontiguousarray(codes)).view(torch.float8_e4m3fn).reshape(value.shape)
    return quantized, torch.from_numpy(scales.reshape(-1)).to(device=value.device, dtype=torch.float32)


def _q_norm_projection_rope(value, q_norm_weight, wq_b_weight, wq_b_channel_scale,
                            positions, phase, epsilon):
    """Normalize, project through the FP8 WQ_B weight with its channel scale, then rotate.

    The name is the specification and the call site confirms it: the result is reshaped to
    ``(-1, heads, 512)`` immediately after, so this produces the whole query row and nothing
    else.  Three already-verified pieces in order - ``_attention_norm``, ``_dense_fp8`` and
    ``_rope_bf16``.

    The docstring at the call site says the normalized row "is otherwise written and reread
    solely by the dynamic quantizer", which is why fusing is legal here: the intermediate has
    no other consumer.  The BF16 narrow after the norm is kept, since it is the boundary the
    unfused path crosses.
    """
    normalized = _attention_norm(value, q_norm_weight, epsilon)
    projected = _dense_fp8(normalized, wq_b_weight, wq_b_channel_scale)
    return _rope_bf16(projected, positions, phase, inverse=False)


def _prefill_q_projection_rope(value, weight, channel_scale, positions, table):
    """FP8 Q projection then rotary, for prefill.

    The prefill sibling of ``q_norm_projection_rope`` minus the norm: this one takes no norm
    weight, because the caller has already normalized, and the call site reshapes the result to
    ``(tokens, 32, 512)``.

    The docstring at the call site names what must be preserved: *"the BF16 projection boundary
    and separate FP32 rotary products used by large prefill"*.  Both follow from the composition
    - ``_dense_fp8`` narrows to the input dtype, and ``_rope_bf16`` computes the rotation in
    FP32 - so the op is that composition rather than a separate formulation.
    """
    projected = _dense_fp8(value, weight, channel_scale)
    return _rope_bf16(projected, positions, table, inverse=False)


def _rope_forward(value, positions, phase):
    return _rope_bf16(value, positions, phase, inverse=False)


def _rope_inverse(value, positions, phase):
    return _rope_bf16(value, positions, phase, inverse=True)


def _prefill_route_write(cache: torch.Tensor, value: torch.Tensor, rows: torch.Tensor):
    """Scatter ``value`` rows into ``cache`` at ``rows``, in place, and return it.

    The destination is the caller's private route workspace: rows are written once each
    and the buffer keeps its other rows, which is why this is an in-place index_copy
    rather than a fresh tensor.
    """
    cache.index_copy_(0, rows.long(), value)
    return cache


def _attention_norm(value: torch.Tensor, weight: torch.Tensor, epsilon: float):
    """RMSNorm over the last dimension, in FP32 with the output narrowed back."""
    working = value.float()
    variance = working.pow(2).mean(dim=-1, keepdim=True)
    return (working * torch.rsqrt(variance + float(epsilon)) * weight.float()).to(value.dtype)


def _bf16_linear_f32(x: torch.Tensor, weight: torch.Tensor):
    """``x @ weight^T`` accumulated in FP32 and returned in FP32.

    The router and gate logits read this, which is why the output stays FP32 rather than
    narrowing: the callers compare and select on it.
    """
    return x.float() @ weight.float().T


def _fp4_pack_g16(value):
    return _pack_fp4(value.reshape(-1, value.shape[-1]), 16)


def _fp4_pack_g32(value):
    return _pack_fp4(value.reshape(-1, value.shape[-1]), 32)




# ---------------------------------------------------------------------------
# Cache gather and the ratio-2 compressor.
#
# Both have their specification in 1Cat's own Python: the C1/C6 branch of
# PagedCSA2Attention._compress is the plain-torch implementation of
# compressor_pair, and index_keys reuses batch_physical_rows, which this tree
# already ported from deepseek_v41_batch_attention.py.
# ---------------------------------------------------------------------------

_HISTORY_ROWS = 8


def _compressor_pair_bf16(kv_history, score_history, kv, score, positions):
    """Write kv/score into the eight-row history ring and combine the pair.

    Verbatim from the C1/C6 branch of 1Cat's ``_compress``: the ring index is
    ``position & (HISTORY_ROWS - 1)``, the pair is taken from ``position & -2`` and its
    successor, the two scores are softmaxed, and the combined latent narrows to BF16.
    The **read happens after the write**, so a position whose pair includes the current
    row sees the value just stored — that ordering is part of the contract, not an
    accident.
    """
    ring = torch.bitwise_and(positions, _HISTORY_ROWS - 1).long()
    kv_history.index_copy_(0, ring, kv)
    score_history.index_copy_(0, ring, score)
    first = torch.bitwise_and(positions, -2)
    a = torch.bitwise_and(first, _HISTORY_ROWS - 1).long()
    b = torch.bitwise_and(first + 1, _HISTORY_ROWS - 1).long()
    gates = torch.stack((score_history[a], score_history[b]), 1).softmax(1)
    return (kv_history[a] * gates[:, 0] + kv_history[b] * gates[:, 1]).to(torch.bfloat16)


def _index_keys(cache: torch.Tensor, pages: torch.Tensor, rows: torch.Tensor, ratio: int):
    """Gather index keys for ``rows`` out of the paged cache.

    ``rows`` are logical positions with ``-1`` marking invalid entries, exactly the form
    ``batch_physical_rows`` resolves: it returns ``-1`` for rows that are negative,
    outside the paged extent, **or whose page id is 0 (unallocated)**, so a single
    ``clamp_min(0)`` plus a zero-fill covers every invalid case.
    """
    from sglang.srt.hardware_backend.hpu.dsv4.attention_layouts import batch_physical_rows

    physical = batch_physical_rows(rows, pages, ratio)
    gathered = cache.index_select(0, physical.clamp_min(0).reshape(-1)).reshape(
        *physical.shape, cache.shape[-1]
    )
    return gathered.masked_fill(physical.unsqueeze(-1) < 0, 0)


def _dense_fp8(input: torch.Tensor, weight: torch.Tensor, channel_scale: torch.Tensor):
    """FP8 weight applied per output channel: ``sum_k input[k] * W[n,k] * scale[n]``.

    ``weight`` holds E4M3 bytes and ``channel_scale`` one FP32 factor per output channel,
    which is the epilogue the sidecar format declares.  The product is formed in FP32 and
    narrowed to the input dtype, so the scale is applied before any rounding.
    """
    dequantized = weight.to(torch.float32) * channel_scale.to(torch.float32).reshape(
        -1, 1
    )
    return (input.to(torch.float32) @ dequantized.T).to(input.dtype)


def _woa_fp8_roundtrip_wide(input: torch.Tensor, weight: torch.Tensor, channel_scale: torch.Tensor):
    """wo_a projection: an FP8 linear whose result is returned in FP32.

    Distinct from ``dense_fp8`` only in the output dtype — the wo_a path keeps FP32 so a
    subsequent epilogue does not round twice.
    """
    dequantized = weight.to(torch.float32) * channel_scale.to(torch.float32).reshape(-1, 1)
    return input.to(torch.float32) @ dequantized.T




def _expert_n256_bf16(ids, q16, s16, lookup, normal: bool = False):
    """Dequantize N256-packed experts to BF16 ``[experts, K, N]``.

    The output is ``[K, N]`` per expert, not ``[N, K]``: 1Cat immediately transposes it
    (``w13_kn.transpose(1, 2)``) because the fused-MoE consumer wants ``[N, K]`` with
    ``permuted_weights=True``.  Producing the stored orientation here matches the
    contract and lets that transpose stay where it is.

    **This is the op the MoE path is built on**: with it, the expert weights are an
    ordinary BF16 tensor and the rest of the layer is ``torch.ops.hpu.mixture_of_experts``
    rather than a Synapse kernel.  That makes the N256 layout inverse
    (``n256_layout.restore_n256_mxfp4_u8`` / ``restore_n256_scale_u8``) the load-bearing
    piece, and both were already ported and verified.

    ``ids`` selects which rows of ``q16``/``s16`` to decode; the caller passes
    ``arange(chunk)`` against an already-sliced weight block, so it is an identity
    selection in the common case and a gather in principle.
    """
    import numpy as np

    from sglang.srt.hardware_backend.hpu.dsv4.mxfp4 import dequantize_mxfp4
    from sglang.srt.hardware_backend.hpu.dsv4.n256_layout import (
        restore_n256_mxfp4_u8,
        restore_n256_scale_u8,
    )

    flat_ids = ids.reshape(-1).long()
    if flat_ids.numel() != q16.shape[0]:
        raise ValueError(
            f"expert_n256 expects one id per weight block, got {flat_ids.numel()} ids "
            f"for {q16.shape[0]} blocks"
        )
    if s16.shape[:2] != q16.shape[:2]:
        raise ValueError("N256 weights and scale planes must agree on experts and blocks")

    packed = restore_n256_mxfp4_u8(q16).cpu().numpy()
    codes = restore_n256_scale_u8(s16).cpu().numpy()
    decoded = dequantize_mxfp4(packed, codes)          # [E, N, K]
    # ``ids`` selects which decoded block each output row takes.  The caller usually passes
    # arange over an already-sliced weight range, where this is the identity, but a gather
    # is the general contract and decoding the wrong expert silently would be worse than
    # doing the extra index_select.
    if not torch.equal(flat_ids, torch.arange(flat_ids.numel(), device=flat_ids.device)):
        decoded = decoded[flat_ids.cpu().numpy()]
    return torch.from_numpy(np.ascontiguousarray(decoded)).to(
        device=q16.device, dtype=torch.bfloat16
    ).transpose(1, 2).contiguous()                      # [E, K, N]


def _paged_attention_bf16(q, swa, main, row_ids, indices, sink, scale):
    """MLA attention over a gathered row list, with an FP32 attention sink.

    Ported from 1Cat's ``sparse_prefill_mla``, which is the plain-torch statement of the
    same computation.  Four details there are load-bearing and are reproduced exactly:

    * **the sink is an extra logit column, not a synthetic K/V row.** It is appended to
      the logits, participates in the softmax denominator, and is then **dropped** from
      the probabilities. So it lowers every attention weight without contributing a value
      — which is what an attention sink is, and it is not the same as a zero K/V row.
    * **the scale is applied to Q in FP32 and then rounded to BF16**, matching the vendor
      path's boundaries. Scaling after the product would round once instead of twice and
      change the last bits.
    * **QK is FP32** (`_bmm_f32`) while probabilities and PV operands are BF16.
    * **``indices < 0`` is the only invalidity signal here**: unmasked gather positions are
      clamped to a zero row so the gather is safe and the masked logits are -inf, which
      keeps them out of the softmax.

    ``row_ids`` selects the row list out of ``cat(swa, main)``; ``indices`` addresses
    positions within that list.  Both come from
    ``attention_layouts.selected_attention_layout``, which this tree already ported.
    """
    if q.dim() != 3:
        raise ValueError("paged attention expects query [tokens, heads, width]")
    tokens, heads, width = q.shape
    if swa.shape[-1] != width or main.shape[-1] != width:
        raise ValueError("swa and main must share the query head width")
    if sink.shape != (heads,):
        raise ValueError(f"sink must be [{heads}], got {tuple(sink.shape)}")
    if indices.shape[0] != tokens:
        raise ValueError("indices must have one row per query")

    # The row list is a gather out of the concatenated caches, in the order the layout
    # built it.  Negative row ids cannot be gathered, so they are clamped and rely on the
    # attention mask to remove their contribution.
    kv = torch.cat((swa, main), 0)
    row_kv = kv.index_select(0, row_ids.reshape(-1).clamp_min(0).long()).reshape(
        -1, width
    )

    columns = indices.shape[1]
    zero_row = row_kv.shape[0]
    # A zero row for invalid gather positions: safe to read, and masked to -inf below.
    padded = torch.cat((row_kv, row_kv.new_zeros((1, width))), 0)
    offsets = torch.arange(columns, device=indices.device)[None, :]
    valid = indices >= 0
    safe = torch.where(valid, indices, zero_row).long()
    values = padded.index_select(0, safe.reshape(-1)).reshape(tokens, columns, width)

    # FP32 scale on Q, then one BF16 rounding — the vendor boundary.
    scaled_query = (q.float() * float(scale)).to(torch.bfloat16)
    logits = torch.bmm(scaled_query.float(), values.float().transpose(1, 2))
    logits = logits.masked_fill(~valid[:, None, :], -torch.inf)
    # Sink as an extra logit column, then dropped after the softmax.
    logits = torch.cat((logits, sink.reshape(1, heads, 1).expand(tokens, heads, 1)), -1)
    probability = torch.softmax(logits, -1)[..., :columns].to(torch.bfloat16)
    return torch.bmm(probability.float(), values.float()).to(torch.bfloat16)


def _index_reduce(dots, weights):
    """Weighted reduction of the 32-query axis: ``scores[r, i] = sum_q w[r,q] * dots[r,q,i]``.

    ``dots`` is ``[requests, 32, columns]`` — the BF16 QK products for the indexer's 32
    queries against each candidate key — and ``weights`` is ``[requests, 32]``, the
    per-query index weights.  The caller then masks with the same ``[requests, columns]``
    validity it used to build the key rows, which is what fixes the output shape.

    **Accumulation is FP32 and the result is returned in the input dtype.**  The 32 terms
    are summed in order at higher precision rather than in BF16, because a weighted sum of
    32 BF16 products that rounds at every step loses more than the products themselves.
    That choice is stated rather than assumed: this op had no Python reference to copy,
    only its call site, so the precision follows the surrounding code's convention (the
    caller wraps the products in an explicit BF16 boundary, implying the reduction happens
    above it).
    """
    if dots.dim() != 3 or weights.shape != (dots.shape[0], dots.shape[1]):
        raise ValueError(
            f"index_reduce expects dots [R, Q, C] and weights [R, Q]; got "
            f"{tuple(dots.shape)} and {tuple(weights.shape)}"
        )
    product = dots.float() * weights.float().unsqueeze(-1)
    return product.sum(1).to(dots.dtype)


def _route_order(flat_ids):
    """Stable sort permutation for ``[1, tokens*6]`` routes, as an inverse map.

    Returns ``inverse`` such that ``result.index_select(0, inverse)`` restores the
    original route order after a consumer has produced results in sorted order.  The sort
    key is ``flat * size + arange(size)``, a **unique** integer, so ordering is total
    without depending on stable-sort support and repeated expert ids cannot swap — the
    same trick ``grouped_ops.ordered_route_rows`` uses on the decode side.
    """
    ids = flat_ids.reshape(-1).int()
    size = ids.numel()
    original = torch.arange(size, device=ids.device, dtype=torch.int32)
    order = (ids * size + original).sort().values.remainder(size).long()
    inverse = torch.empty(size, dtype=torch.int64, device=ids.device)
    inverse.scatter_(0, order, original.long())
    return inverse


def _route_reduce(result, inverse):
    """Return results from sorted-route order to the caller's original route order."""
    if result.dim() < 1 or result.shape[0] != inverse.numel():
        raise ValueError(
            f"route_reduce expects one result per route ({inverse.numel()}), got "
            f"{tuple(result.shape)}"
        )
    return result.index_select(0, inverse.long())


def _prefill_mla_mme(q, cache, indices, sink, scale, lengths):
    """Sparse MLA prefill, ported verbatim from 1Cat's ``sparse_prefill_mla``.

    That function is the plain-torch statement of this op, so the four precision
    boundaries it documents are reproduced rather than inferred:

    * the scale is applied to Q **in FP32 and then rounded to BF16**, matching the vendor
      path. Scaling after the product would round once instead of twice;
    * QK is an **FP32** bmm while the probabilities and the PV operands are BF16;
    * the **sink is an extra logit column**, appended before the softmax and dropped after
      it, so it lowers every weight without contributing a value;
    * invalid positions are clamped to an appended **zero row** so the gather is safe, and
      the corresponding logits are ``-inf``. Three things make a position invalid here:
      a negative id, an id past the cache, and an id past that row's ``lengths``.

    ``lengths`` is per query, not a scalar: a caller may pass full columns for a
    uniformly-shaped tile, which is what the decode-side caller does.
    """
    if q.dim() != 3 or q.shape[2] != 512:
        raise ValueError("sparse MLA query requires [tokens, heads, 512]")
    tokens, heads, width = q.shape
    if cache.dim() != 2 or cache.shape[1] != width:
        raise ValueError("sparse MLA cache must be [rows, 512]")
    if indices.dim() != 2 or indices.shape[0] != tokens:
        raise ValueError("indices must have one row per query")
    if sink.shape != (heads,) or lengths.shape != (tokens,):
        raise ValueError("sink must be [heads] and lengths must be [tokens]")

    columns, zero_row = indices.shape[1], cache.shape[0]
    padded = torch.cat((cache, cache.new_zeros((1, width))), 0)
    offsets = torch.arange(columns, device=indices.device)[None, :]
    valid = (indices >= 0) & (indices < zero_row) & (offsets < lengths[:, None])
    safe = torch.where(valid, indices, zero_row).long()
    values = padded.index_select(0, safe.reshape(-1)).reshape(tokens, columns, width)

    # FP32 scale on Q, then one BF16 rounding — the vendor boundary.
    scaled_query = (q.float() * float(scale)).to(torch.bfloat16)
    logits = torch.bmm(scaled_query.float(), values.float().transpose(1, 2))
    logits = logits.masked_fill(~valid[:, None, :], -torch.inf)
    # Sink as an extra logit column, dropped after the softmax.
    logits = torch.cat((logits, sink.reshape(1, heads, 1).expand(tokens, heads, 1)), -1)
    probability = torch.softmax(logits, -1)[..., :columns].to(torch.bfloat16)
    return torch.bmm(probability.float(), values.float()).to(torch.bfloat16)


def _q_projection_rope(input, weight, channel_scale, position, table):
    """Fused Q projection followed by rotary embedding.

    The call sites state the composition exactly: the unfused path is
    ``self._rope(self.linear(value, weight).reshape(-1, heads, 512), positions)``, so this
    is that same sequence with the FP8 per-channel scale folded into the projection.

    **One BF16 boundary between the projection and the rotation**, because that is where
    the unfused path has it: ``linear`` narrows to the input dtype and ``_rope`` reads that.
    Composing at higher precision would be a different computation, not a faster one.
    """
    from sglang.srt.hardware_backend.hpu.dsv4.native_ops import _rope_bf16

    dequantized = weight.to(torch.float32) * channel_scale.to(torch.float32).reshape(-1, 1)
    projected = (input.to(torch.float32) @ dequantized.T).to(input.dtype)
    return _rope_bf16(projected, position, table, inverse=False)


def _woa_fp8(input, weight, channel_scale):
    """wo_a FP8 projection returning the input dtype.

    The sibling of ``woa_fp8_roundtrip_wide``, which keeps FP32 for a further epilogue.
    Both exist because the two callers differ only in that boundary.
    """
    dequantized = weight.to(torch.float32) * channel_scale.to(torch.float32).reshape(-1, 1)
    return (input.to(torch.float32) @ dequantized.T).to(input.dtype)


# --- FP4 KV packing (fp4_pack_g16 / g32) -----------------------------------
#
# 1Cat ships `_pack_fp4_torch` as the plain-torch statement of both ops, so this is a
# transcription rather than an inference.  The awkward parts are all deliberate and are
# kept verbatim: the thresholds are compared BEFORE any division because HPU's
# reciprocal-based division can move an exact FP4 midpoint to either side of a tie; the
# alternating strict/non-strict comparisons encode nearest-even; and a value of exactly
# zero is forced to the zero code because at the minimum scale some thresholds are
# subnormal and the TPC flushes them.


def _sign_bit(value: torch.Tensor) -> torch.Tensor:
    """Sign of the value read from its bit pattern.

    ``signbit`` may lower to a floating comparison on HPU and lose negative zero, which
    would change the packed code, so the sign is taken from the raw bits instead.
    """
    dtype = torch.int16 if value.dtype in (torch.bfloat16, torch.float16) else torch.int32
    return value.contiguous().view(dtype) < 0


def _e4m3_encode(value: torch.Tensor) -> torch.Tensor:
    """Finite saturating round-to-nearest-even; preserve the sign of zero."""
    magnitude = value.float().abs().clamp(max=448.0)
    exponent = torch.floor(torch.log2(magnitude.clamp_min(2**-6)))
    mantissa = torch.round(magnitude * torch.exp2(3.0 - exponent)).to(torch.int32)
    normal = ((exponent.to(torch.int32) + 7) << 3) + mantissa - 8
    subnormal = torch.round(magnitude * 512.0).to(torch.int32)
    code = torch.where(magnitude < 2**-6, subnormal, normal).clamp(0, 126)
    code = torch.where(torch.isnan(value), 127, code)
    return (code | (_sign_bit(value).to(torch.int32) << 7)).to(torch.uint8)


def _nan_like(value: torch.Tensor) -> torch.Tensor:
    """Float32 NaNs shaped like ``value``, from their bit pattern: a NaN *scalar* is a node the Habana graph compiler
    refuses ("Scalar NaN is not supported in graph mode"), so each one split the compiled step into another recipe."""
    return torch.full_like(value, 0x7FC00000, dtype=torch.int32).view(torch.float32)


def _e4m3_decode(code: torch.Tensor) -> torch.Tensor:
    bits = code.to(torch.int32)
    exponent, mantissa = (bits >> 3) & 15, bits & 7
    normal = (1.0 + mantissa.float() / 8.0) * torch.exp2(exponent.float() - 7.0)
    value = torch.where(exponent == 0, mantissa.float() * 2**-9, normal)
    value = torch.where((bits & 127) == 127, _nan_like(value), value)
    return torch.where((bits & 128) != 0, -value, value)


def _pack_fp4(value: torch.Tensor, group: int) -> torch.Tensor:
    """Pack BF16 activations to FP4 codes plus one scale byte per group."""
    groups = value.float().unflatten(-1, (-1, group))
    maximum = groups.abs().amax(-1)
    if group == 16:
        # The E4M3 scale for a group of 16.  The 6 * 2**-9 floor keeps the encoded scale
        # finite when the whole group is zero.
        code = _e4m3_encode(maximum.clamp_min(6 * 2**-9) / 6.0)
        scale = _e4m3_decode(code)
    else:
        exponent = torch.ceil(torch.log2(maximum.clamp_min(6 * 2**-126) / 6.0))
        code, scale = (exponent + 127).to(torch.uint8), torch.exp2(exponent)
    magnitude = groups.abs()
    codes = torch.zeros_like(groups, dtype=torch.int32)
    # Alternating > and >= give nearest-even at the midpoints; comparing against
    # boundary * scale avoids a division entirely.
    for index, boundary in enumerate((0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0)):
        threshold = scale.unsqueeze(-1) * boundary
        upper = magnitude >= threshold if index % 2 else magnitude > threshold
        codes = codes + upper.to(torch.int32)
    codes = torch.where(magnitude == 0, 0, codes)
    values = codes.to(torch.uint8).flatten(-2) | (_sign_bit(value).to(torch.uint8) << 3)
    packed = values[..., 0::2] | (values[..., 1::2] << 4)
    return torch.cat((packed, code), dim=-1)






def _expert_n256_moe_bf16(x, ids, router, q13, q2, s13, s2, lookup, normal: bool = False):
    """Full N256 MoE: gate/up, SiLU, down, weighted sum, per route.

    Shaped by ``moe_shape`` in the original: ``x`` is ``[tokens, K]``, ``ids`` and ``router``
    are ``[tokens, topk]`` with FP32 router weights, and the two weight tensors dequantize to
    ``[routes, K, 2I]`` and ``[routes, I, K]`` — so ``N13 == 2 * K2`` and ``N2 == K``.  **The
    gate is the first half of the w13 output and up is the second**, which is the ordering
    the shared-expert path also uses.

    **The weights are decoded whole and then gathered per route**, whereas the kernel
    decodes only the experts it needs.  With a full 384-expert table that is the dominant
    cost and is asymptotically worse than the original — the same trade already recorded for
    ``mxfp4_shared_linear``.  It is stated rather than hidden, and a caller that cares can
    hoist ``_expert_n256_bf16`` outside a loop.

    Accumulation is FP32 and the result narrows once, because a BF16 round per route would
    compound across ``topk``.
    """
    if x.dim() != 2 or ids.shape[0] != x.shape[0] or router.shape != ids.shape:
        raise ValueError(
            "N256 MoE expects x [tokens, K] and ids/router [tokens, topk]; got "
            f"x{tuple(x.shape)} ids{tuple(ids.shape)} router{tuple(router.shape)}"
        )
    tokens, topk = ids.shape
    names = torch.arange(q13.shape[0], dtype=torch.int64, device=q13.device)
    w13 = _expert_n256_bf16(names, q13, s13, lookup, normal)     # [E, K, 2I]
    w2 = _expert_n256_bf16(names, q2, s2, lookup, normal)        # [E, I, K]
    k, doubled = w13.shape[1], w13.shape[2]
    inter = doubled // 2
    if w2.shape[1] != inter or w2.shape[2] != k:
        raise ValueError(
            f"w13 {tuple(w13.shape)} and w2 {tuple(w2.shape)} do not satisfy N13=2*K2, N2=K"
        )

    out = torch.zeros((tokens, k), dtype=torch.float32, device=x.device)
    xf = x.float()
    for t in range(tokens):
        for slot in range(topk):
            expert = int(ids[t, slot])
            if not 0 <= expert < w13.shape[0]:
                raise ValueError(f"route ({t},{slot}) names expert {expert} out of range")
            projected = xf[t] @ w13[expert].float()             # [2I]
            gate, up = projected[:inter], projected[inter:]
            middle = torch.nn.functional.silu(gate) * up
            out[t] += float(router[t, slot]) * (middle @ w2[expert].float())
    return out.to(x.dtype)


def _n256_moe_core(x, ids, router, q13, q2, s13, s2, lookup, channel13, channel2, normal,
                   x_override=None):
    """The one computation behind every ``expert_n256_moe_*`` variant.

    The seventeen registered variants differ only in how their arguments arrive: the ``fp8``
    ones pass per-output-channel scales, the ``prequant`` ones pass an already-quantized
    activation plus its scale instead of ``x``, the ``resident_*`` one passes dequantized
    weights, and ``horizontal`` / ``fused`` / ``direct_finalize`` / ``prefetch_w2`` /
    ``fused_reduce`` name fusion strategies.  **None of those change the arithmetic**, so they
    share this body and differ only in the wiring around it.

    ``channel13``/``channel2`` are per-output-channel BF16 multipliers applied to the
    dequantized weight, which is the ``_fp8_channel`` tensor ``n256_shards.runtime_specs``
    declares.  ``x_override`` carries a pre-quantized activation that has already been scaled
    back to FP32, so the core never needs to know which path produced it.
    """
    # The output is BF16 regardless of how the activation arrived.  A MoE result feeds the
    # residual stream, so its dtype is the model's activation dtype; following the input's
    # would return FP8 for the prequant path and FP32 for a dequantized one, neither of
    # which is what the caller consumes.
    out_dtype = torch.bfloat16
    if x_override is not None:
        x = x_override
    if x.dim() != 2 or ids.shape[0] != x.shape[0] or router.shape != ids.shape:
        raise ValueError(
            "N256 MoE expects x [tokens, K] and ids/router [tokens, topk]; got "
            f"x{tuple(x.shape)} ids{tuple(ids.shape)} router{tuple(router.shape)}"
        )
    tokens, topk = ids.shape
    names = torch.arange(q13.shape[0], dtype=torch.int64, device=q13.device)
    w13 = _expert_n256_bf16(names, q13, s13, lookup, normal)     # [E, K, 2I]
    w2 = _expert_n256_bf16(names, q2, s2, lookup, normal)        # [E, I, K]
    if channel13 is not None:
        w13 = (w13.float() * channel13.float().reshape(w13.shape[0], 1, -1)).to(w13.dtype)
    if channel2 is not None:
        w2 = (w2.float() * channel2.float().reshape(w2.shape[0], 1, -1)).to(w2.dtype)
    k, doubled = w13.shape[1], w13.shape[2]
    inter = doubled // 2
    if w2.shape[1] != inter or w2.shape[2] != k:
        raise ValueError(
            f"w13 {tuple(w13.shape)} and w2 {tuple(w2.shape)} do not satisfy N13=2*K2, N2=K"
        )
    out = torch.zeros((tokens, k), dtype=torch.float32, device=x.device)
    xf = x.float()
    for t in range(tokens):
        for slot in range(topk):
            expert = int(ids[t, slot])
            if not 0 <= expert < w13.shape[0]:
                raise ValueError(f"route ({t},{slot}) names expert {expert} out of range")
            projected = xf[t] @ w13[expert].float()
            gate, up = projected[:inter], projected[inter:]
            middle = torch.nn.functional.silu(gate) * up
            out[t] += float(router[t, slot]) * (middle @ w2[expert].float())
    return out.to(out_dtype)


def _grouped_n256_fp8(x, sx, ids, route, q13, q2, s13, s2, lookup, channel13, channel2):
    """N256 MoE over an already-quantized activation, as a ``prequant`` variant.

    Same computation as ``_n256_moe_core``; the differences are only in naming and wiring:
    the activation arrives quantized with its own scale ``sx`` instead of BF16, and the
    routing weights arrive as ``route`` instead of ``router``.  There is no ``normal``
    argument because this entry is FP8-only, so ``normal=True``.

    **The activation is reconstructed as ``x * sx``** rather than re-quantized, because a
    caller that already quantized it has already chosen the scale; re-deriving one here
    would compound two roundings.
    """
    # x arrives as [G, M, H] - the C++ shape check is x.dim() == 3 with M in {1,4,8,16} - but the
    # shared core takes [tokens, K].  Passing it through unflattened made the core reject every
    # call with "N256 MoE expects x [tokens, K]".  Flatten the leading two axes and the scale with
    # them; that is the same rows in the same order.
    flat = x.reshape(-1, x.shape[-1])
    scales = sx.to(torch.float32).reshape(-1)
    if scales.numel() != flat.shape[0]:
        raise ValueError(
            f"grouped_n256_fp8: {scales.numel()} scales for {flat.shape[0]} rows"
        )
    activation = flat.to(torch.float32) * scales.reshape(-1, 1)
    # ids and route carry the same [G, M, ...] leading axes as x, so they flatten together.
    flat_ids = ids.reshape(-1, ids.shape[-1])
    flat_route = route.reshape(-1, route.shape[-1])
    return _n256_moe_core(
        flat, flat_ids, flat_route, q13, q2, s13, s2, lookup, channel13, channel2, True,
        x_override=activation,
    )


def _variant(fp8: bool, prequant: bool):
    """Build a variant entry point with the right argument wiring."""

    def run(x, ids, router, q13, q2, s13, s2, lookup, *rest):
        # Trailing arguments in schema order: [channel13, channel2,] [quantized,
        # activation_scale,] normal.
        args = list(rest)
        normal = bool(args.pop()) if args and isinstance(args[-1], (bool, int)) else False
        channel13 = channel2 = None
        if fp8:
            channel13, channel2 = args.pop(0), args.pop(0)
        override = None
        if prequant:
            quantized, activation_scale = args.pop(0), args.pop(0)
            override = quantized.to(torch.float32) * activation_scale.to(torch.float32).reshape(
                quantized.shape[0], -1
            )
        return _n256_moe_core(
            x, ids, router, q13, q2, s13, s2, lookup, channel13, channel2, normal,
            x_override=override,
        )

    return run


def _control_projection(input, weight):
    """The TPC control gate projection: ``F.linear(input, weight)``.

    The unfused path next to the call site is literally ``F.linear(flat, fn)``, so this is
    the specification rather than an approximation.  ``control_gemv``,
    ``control_batch4`` and ``control_prefetch`` differ only in how many rows they take and
    whether they prefetch the weight; all three compute this product.

    FP32 in and out, because the caller keeps the gate in FP32 to split it into projection
    and reciprocal-RMS halves.

    ``control_gemv_rrms_bf16`` is **not** implemented: it fuses a reciprocal-RMS of the
    *input* (not of the projection) into one return value, and which of the two the single
    output carries is not stated in the Python.  The unfused path shows
    ``projection`` and ``rrms`` computed independently, so returning either would be a
    guess about a fused contract.
    """
    return torch.nn.functional.linear(input.float(), weight.float())


def _batch_mla_mme(q, swa, main, row_ids, indices, sink, scale, lengths):
    """Batched MLA over a gathered row list, with per-request lengths.

    The call site states the whole wiring, so nothing here is inferred:

        current = rows[start:stop]                       # physical row ids, -1 invalid
        local   = arange(B*width).reshape(B, width)      # positions in the row list
        indices = where(current >= 0, local, -1)
        lengths = where(active, width, 0)
        op(q, swa, main, current.reshape(1, -1), indices, sink, scale, lengths)

    So ``row_ids`` is the flattened row list, ``indices`` addresses positions inside it with
    ``-1`` for invalid, and ``lengths`` gates whole requests.  **The four gather variants --
    paged, packed, sram and vector -- differ only in how the keys are gathered**, which is a
    memory-movement strategy rather than different arithmetic, so they share this body.

    This is ``paged_attention_bf16`` plus per-request lengths: the sink stays an extra logit
    column appended before the softmax and dropped after it, the scale is applied to Q in
    FP32 then rounded to BF16, and QK stays FP32.
    """
    if q.dim() != 3:
        raise ValueError("batch MLA expects query [tokens, heads, width]")
    tokens, heads, width = q.shape
    if swa.shape[-1] != width or main.shape[-1] != width:
        raise ValueError("swa and main must share the query head width")
    if sink.shape != (heads,):
        raise ValueError(f"sink must be [{heads}], got {tuple(sink.shape)}")
    if indices.shape[0] != tokens or lengths.shape != (tokens,):
        raise ValueError("indices need one row per query and lengths one entry per query")

    kv = torch.cat((swa, main), 0)
    row_kv = kv.index_select(0, row_ids.reshape(-1).clamp_min(0).long()).reshape(-1, width)
    columns = indices.shape[1]
    zero_row = row_kv.shape[0]
    padded = torch.cat((row_kv, row_kv.new_zeros((1, width))), 0)
    offsets = torch.arange(columns, device=indices.device)[None, :]
    # Both gates: a row is valid only if its index is real AND its request still has length.
    valid = (indices >= 0) & (offsets < lengths[:, None])
    safe = torch.where(valid, indices, zero_row).long()
    values = padded.index_select(0, safe.reshape(-1)).reshape(tokens, columns, width)

    scaled_query = (q.float() * float(scale)).to(torch.bfloat16)
    logits = torch.bmm(scaled_query.float(), values.float().transpose(1, 2))
    logits = logits.masked_fill(~valid[:, None, :], -torch.inf)
    logits = torch.cat((logits, sink.reshape(1, heads, 1).expand(tokens, heads, 1)), -1)
    probability = torch.softmax(logits, -1)[..., :columns].to(torch.bfloat16)
    return torch.bmm(probability.float(), values.float()).to(torch.bfloat16)


def _fp4_decode(code: torch.Tensor) -> torch.Tensor:
    """E2M1 code to value: 0, .5, 1, 1.5, 2, 3, 4, 6 with the sign in bit 3."""
    magnitude = code.to(torch.int32) & 7
    value = torch.where(
        magnitude < 4,
        magnitude.float() * 0.5,
        torch.where(magnitude < 6, magnitude.float() - 2.0, magnitude.float() * 2.0 - 8.0),
    )
    return torch.where((code.to(torch.int32) & 8) != 0, -value, value)


def _ue8m0_decode(code: torch.Tensor) -> torch.Tensor:
    value = torch.exp2(code.float() - 127.0)
    return torch.where(code == 255, _nan_like(value), value)


def _unpack_fp4(packed: torch.Tensor, width: int, group: int) -> torch.Tensor:
    """Inverse of the FP4 packer: nibbles times the per-group scale, as BF16."""
    values = packed[..., : width // 2]
    codes = torch.stack((values & 15, values >> 4), dim=-1).flatten(-2)
    values = _fp4_decode(codes).unflatten(-1, (-1, group))
    scale_codes = packed[..., width // 2 : width // 2 + width // group]
    scales = _e4m3_decode(scale_codes) if group == 16 else _ue8m0_decode(scale_codes)
    return (values * scales.unsqueeze(-1)).flatten(-2).to(torch.bfloat16)


def _fp4_write_core(main, index, main_value, index_value, packed_slots, decoded=None,
                    decoded_slots=None):
    """Pack the two cache rows and write them, optionally mirroring an unpacked copy.

    The unfused path states the whole thing:

        cache.index[slots] = pack_fp4(index_value, 32)
        packed_main = pack_fp4(main_value, 16)
        cache.main[slots] = packed_main
        if decoded_kv_state:
            cache.decoded_main[slots] = unpack_fp4(packed_main)

    So the main cache stores the group-16 packing and the index cache the group-32 packing,
    and the decoded mirror is the **unpacked form of the main packing** — not a re-quantized
    one.  Unpacking what was written rather than recomputing guarantees the mirror agrees
    with the cache bit for bit.

    ``fp4_paged_decoded_write`` differs only in taking a second slot vector, because the
    packed cache and the decoded mirror are indexed separately.

    Returns a trivial completion marker: this implementation writes synchronously, so the
    marker is complete on return.  The original returns a device fence whose contents are
    opaque to the caller.
    """
    width = main_value.shape[-1]
    slots = packed_slots.long().reshape(-1)
    packed_main = _pack_fp4(main_value.reshape(-1, width), 16)
    main.index_copy_(0, slots, packed_main)
    index.index_copy_(0, slots, _pack_fp4(index_value.reshape(-1, index_value.shape[-1]), 32))
    if decoded is not None:
        target = (decoded_slots if decoded_slots is not None else packed_slots).long().reshape(-1)
        decoded.index_copy_(0, target, _unpack_fp4(packed_main, width, 16))
    return torch.zeros(1, dtype=torch.int32, device=main.device)


def _fp4_cache_write(main, index, main_value, index_value, position):
    return _fp4_write_core(main, index, main_value, index_value, position)


def _fp4_decoded_write(main, index, main_value, index_value, position, decoded):
    return _fp4_write_core(main, index, main_value, index_value, position, decoded=decoded)


def _fp4_paged_decoded_write(main, index, main_value, index_value, packed_position,
                             decoded_position, decoded):
    return _fp4_write_core(main, index, main_value, index_value, packed_position,
                           decoded=decoded, decoded_slots=decoded_position)


def _state_rows_write(cache, value, rows):
    """Scatter ``value`` rows into ``cache`` at ``rows``, in place.

    A state-row write is a plain indexed store: the rows are distinct, so there is no
    accumulation and no ordering dependency between them.
    """
    cache.index_copy_(0, rows.long().reshape(-1), value)
    return cache


def _state_rows_ordered(cache, value, rows):
    """The non-mutating form of the same store.

    Returns a new tensor with the rows written, leaving ``cache`` untouched.  1Cat registers
    this separately so a caller can read the result without the store escaping into the
    source, and the distinction matters because the mutating form aliases its input.
    """
    out = cache.clone()
    out.index_copy_(0, rows.long().reshape(-1), value)
    return out


def _state_rows_read(cache, rows, completion):
    """Gather rows out of ``cache``.

    ``completion`` is a device fence in the original, ordering this read after whatever wrote
    those rows.  This implementation reads synchronously, so the fence is accepted and not
    consulted -- the same substitution recorded for the FP4 cache writes.
    """
    return cache.index_select(0, rows.long().reshape(-1))


def _final_collapse_norm(residual, pre_mix, weight, epsilon):
    """Collapse the four pre-mix streams, then RMS-normalize — the decoder tail.

    The unfused path next to the call site is exactly these two steps:

        value = (residual.float() * pre_mix.unsqueeze(-1)).sum(1).to(residual.dtype)
        return final_rms_norm(value, weight, eps)

    So the collapse is a **weighted sum over the four streams in FP32, narrowed once**, and
    the norm is the same RMSNorm ``attention_norm_bf16`` implements — ``final_rms_norm``
    literally dispatches to it for the shapes that qualify.

    The narrow between the two steps is deliberate: the collapse rounds to the residual
    dtype before the norm reads it, so composing in higher precision would be a different
    computation rather than a tighter one.
    """
    value = (residual.float() * pre_mix.unsqueeze(-1)).sum(1).to(residual.dtype)
    return _attention_norm(value, weight, epsilon)




def _compressor_batch_bf16(kv_history, score_history, kv, score, position, slots):
    """Ratio-2 compressor over a C128 block, reading pairs and then updating the ring.

    Verbatim from the wide-branch of 1Cat's ``_compress``.  A C128 block is wider than the
    eight-row history ring, so **pairs are read from the current block wherever possible and
    from the prior ring only at the leading boundary**, and the ring is updated **after all
    reads** so a row cannot alias within the transaction.

    ``first`` is ``position & -2``: the pair is the even/odd couple containing the position.
    ``slots`` is the ring index for each row, which the caller computes as ``position & 7``;
    it is taken as given rather than recomputed, because a paged caller may have derived it
    from a different base.
    """
    if position.numel() != kv.shape[0]:
        raise ValueError("compressor_batch expects one position per kv row")
    first = torch.bitwise_and(position, -2)
    base, tokens = position[0], position.numel()
    local_a, local_b = first - base, first + 1 - base
    valid_a = (local_a >= 0) & (local_a < tokens)
    valid_b = (local_b >= 0) & (local_b < tokens)
    clamp_a = local_a.clamp(0, tokens - 1).long()
    clamp_b = local_b.clamp(0, tokens - 1).long()
    current_a = kv.index_select(0, clamp_a)
    current_b = kv.index_select(0, clamp_b)
    score_a = score.index_select(0, clamp_a)
    score_b = score.index_select(0, clamp_b)
    ring_a = torch.bitwise_and(first, _HISTORY_ROWS - 1).long()
    ring_b = torch.bitwise_and(first + 1, _HISTORY_ROWS - 1).long()
    pair_a = torch.where(valid_a.unsqueeze(-1), current_a, kv_history[ring_a])
    pair_b = torch.where(valid_b.unsqueeze(-1), current_b, kv_history[ring_b])
    pair_score_a = torch.where(valid_a.unsqueeze(-1), score_a, score_history[ring_a])
    pair_score_b = torch.where(valid_b.unsqueeze(-1), score_b, score_history[ring_b])
    gates = torch.stack((pair_score_a, pair_score_b), 1).softmax(1)
    latent = (pair_a * gates[:, 0] + pair_b * gates[:, 1]).to(kv.dtype)
    # The ring update comes after every read above, which is what makes the transaction
    # non-aliasing: a row written here may be a row pair_a/pair_b just read.
    tail = min(tokens, _HISTORY_ROWS)
    kv_history.index_copy_(0, slots[-tail:].long(), kv[-tail:])
    score_history.index_copy_(0, slots[-tail:].long(), score[-tail:])
    return latent


def _candidate_gather_f32(common, blocks, positions, ratio):
    """Expand candidate blocks into per-row keys and gather their scores.

    The unfused branch next to the call site states both outputs:

        rows = blocks.unsqueeze(-1) * 8 + arange(8)
        rows = where(blocks.unsqueeze(-1) >= 0, rows, -1).flatten(1)
        count = ((positions + 1) // ratio).unsqueeze(-1)
        scores = common.gather(1, rows.clamp(0, source_rows-1))
        scores = scores.masked_fill(
            (rows < 0) | (rows >= source_rows) | (rows >= count), -inf)

    So each block id expands to the **eight rows it names** (``block * 8 + i``), an absent
    block becomes eight ``-1`` rows, and a row is invalid not only when it is negative or
    past the source but **when it is past the visible count** — the third term is what makes
    the gather respect the request's position rather than the whole source.

    Returning ``rows`` alongside the scores is what lets the caller keep the provenance of
    each gathered value; a scores-only return would lose it, and the selection step needs it.
    """
    source_rows = common.shape[1]
    offsets = torch.arange(8, device=common.device, dtype=torch.int32)
    rows = (blocks.unsqueeze(-1) * 8 + offsets).flatten(1)
    rows = torch.where(
        blocks.unsqueeze(-1).expand(-1, -1, 8).flatten(1) >= 0, rows, -1
    )
    count = ((positions + 1) // ratio).unsqueeze(-1)
    gathered = common.gather(1, rows.clamp(0, source_rows - 1).long())
    gathered = gathered.masked_fill(
        (rows < 0) | (rows >= source_rows) | (rows >= count), -torch.inf
    )
    return gathered, rows


def _compressor_batch_gather_f32(kv_history, score_history, kv, score, position, slots):
    """The gather half of the pair compressor, returning its four inputs stacked.

    The caller states the contract immediately after the call:

        pair = op(kv_history, score_history, kv, score, positions, slots)
        gates = stack((pair[:, 2], pair[:, 3]), 1).softmax(1)
        latent = (pair[:, 0] * gates[:, 0] + pair[:, 1] * gates[:, 1]).to(value.dtype)

    So the result is ``[tokens, 4, width]`` — the two kv rows then the two score rows — and
    **the caller does the softmax and the ring write**.  That separation is the whole point of
    this variant: it reads only, so a scheduler that owns the write ordering can place it,
    whereas ``compressor_batch_bf16`` reads and writes in one call and therefore owns its own
    non-aliasing guarantee.

    The pair selection is identical to ``compressor_batch_bf16``: ``first = position & -2``,
    rows from the current block where the partner is in range and from the ring at the leading
    boundary.  ``slots`` is accepted for signature compatibility and unused here, because
    nothing is written.
    """
    if position.numel() != kv.shape[0]:
        raise ValueError("compressor_batch_gather expects one position per kv row")
    first = torch.bitwise_and(position, -2)
    base, tokens = position[0], position.numel()
    local_a, local_b = first - base, first + 1 - base
    valid_a = (local_a >= 0) & (local_a < tokens)
    valid_b = (local_b >= 0) & (local_b < tokens)
    clamp_a = local_a.clamp(0, tokens - 1).long()
    clamp_b = local_b.clamp(0, tokens - 1).long()
    ring_a = torch.bitwise_and(first, _HISTORY_ROWS - 1).long()
    ring_b = torch.bitwise_and(first + 1, _HISTORY_ROWS - 1).long()
    pair_a = torch.where(valid_a.unsqueeze(-1), kv.index_select(0, clamp_a), kv_history[ring_a])
    pair_b = torch.where(valid_b.unsqueeze(-1), kv.index_select(0, clamp_b), kv_history[ring_b])
    score_a = torch.where(
        valid_a.unsqueeze(-1), score.index_select(0, clamp_a), score_history[ring_a]
    )
    score_b = torch.where(
        valid_b.unsqueeze(-1), score.index_select(0, clamp_b), score_history[ring_b]
    )
    return torch.stack((pair_a, pair_b, score_a, score_b), dim=1)


def _fp4_roundtrip_g32(value):
    """Pack and immediately unpack at group 32: the KV codec's round trip.

    The unfused path next to the call site is literally
    ``unpack_fp4(pack_fp4(value, group), value.shape[-1], group)``, so this is that
    composition rather than new arithmetic.  It exists because a caller wants to know what
    the codec costs without materialising the packed form, and returns BF16 of the same
    shape as its input.
    """
    width = value.shape[-1]
    packed = _pack_fp4(value.reshape(-1, width), 32)
    return _unpack_fp4(packed, width, 32).reshape(value.shape)


def _prefill_mhc_collapse(residual, previous_pre):
    """Collapse the four pre-mix streams: ``(residual * pre[..., None]).sum(1)``.

    The unfused branch next to the call site is
    ``(residual.float() * previous_pre.unsqueeze(-1)).sum(1).to(residual.dtype)`` — the same
    collapse ``final_collapse_norm`` performs as its first step, **without the norm**.  The
    FP32 accumulation and the single narrowing are both part of that expression and are kept:
    summing four BF16 products in BF16 would lose a bit per add.
    """
    return (residual.float() * previous_pre.unsqueeze(-1)).sum(1).to(residual.dtype)


def _prefill_main_decode(packed, table, logical, ratio):
    """Resolve logical rows through the page table and decode the packed KV rows.

    The unfused path is three lines:

        width   = 128 // ratio
        shift   = width.bit_length() - 1
        blocks  = table.index_select(0, (logical >> shift).long())
        physical = blocks * width + (logical & (width - 1))
        return unpack_fp4(packed.index_select(0, physical.long()))

    A packed row is 288 bytes, which is ``512/2 + 512/16`` — the group-16 packing of a
    512-wide row — so the decode uses width 512 and group 16 regardless of ``ratio``.

    ``ratio == 0`` means the caller has **already gathered** the compressed rows (the compact
    path does this to keep the decoder's source access bounded), so the page lookup is skipped
    and ``logical`` indexes the gathered rows directly.  That is why the compact caller can
    pass 0 where the paged caller passes a real ratio: the same op serves both, and the flag
    is what distinguishes them.
    """
    width = _KV_CODEC_WIDTH
    if int(ratio) == 0:
        rows = packed.index_select(0, logical.long())
        return _unpack_fp4(rows, width, _KV_CODEC_GROUP)
    block_width = 128 // int(ratio)
    shift = block_width.bit_length() - 1
    blocks = table.index_select(0, torch.bitwise_right_shift(logical, shift).long())
    physical = blocks * block_width + torch.bitwise_and(logical, block_width - 1)
    return _unpack_fp4(packed.index_select(0, physical.long()), width, _KV_CODEC_GROUP)


_KV_CODEC_WIDTH = 512
_KV_CODEC_GROUP = 16


def _prefill_mhc_post(value, residual, post, comb):
    """Re-expand the collapsed stream: ``value * post + sum(comb * residual)``.

    The unfused path is ``hc_post`` verbatim:

        mixed = (comb.unsqueeze(-1) * residual.float().unsqueeze(2)).sum(1)
        return (value.float().unsqueeze(1) * post.unsqueeze(-1) + mixed).to(value.dtype)

    So the combination weights ``comb`` mix the four residual streams in FP32, the value is
    scaled by ``post``, and the two are added before one narrowing.  The FP32 span covers both
    the mix and the add — narrowing between them would round twice.
    """
    mixed = (comb.unsqueeze(-1) * residual.float().unsqueeze(2)).sum(1)
    return (value.float().unsqueeze(1) * post.unsqueeze(-1) + mixed).to(value.dtype)


def _packed_attention(q, swa, main, indices, sink, scale, lengths=None):
    """MLA attention where the row list is simply ``cat(swa, main)``.

    The ``packed_attention_*`` family differs from ``paged_attention_*`` in exactly one way:
    **there is no ``row_ids`` intermediate.**  The cache is already the row list, so
    ``indices`` address ``cat(swa, main)`` directly.  Everything else — the sink as an extra
    logit column dropped after the softmax, the FP32 scale on Q followed by one BF16
    rounding, FP32 QK — is the same attention, so this reuses the body rather than restating
    it.

    ``lengths`` gates whole requests when present.  The ``ordered_*`` variants also carry
    completion fences and four fusion flags; **the fences are accepted and not consulted**
    because this implementation is synchronous, and the flags name scheduling strategies over
    the same arithmetic.  That is the substitution already recorded for the FP4 writes and
    ``state_rows_read``, extended here.
    """
    row_ids = torch.arange(swa.shape[0] + main.shape[0], dtype=torch.int32, device=q.device).reshape(1, -1)
    if lengths is None:
        lengths = torch.full(
            (q.shape[0],), indices.shape[1], dtype=torch.int32, device=q.device
        )
    return _batch_mla_mme(q, swa, main, row_ids, indices, sink, scale, lengths)


def _packed_attention_plain(q, swa, main, indices, sink, scale):
    return _packed_attention(q, swa, main, indices, sink, scale)


def _packed_attention_lengths(q, swa, main, indices, sink, scale, lengths):
    return _packed_attention(q, swa, main, indices, sink, scale, lengths)


def _packed_attention_ordered_lengths(q, swa, main, indices, sink, scale, lengths,
                                      completion, valid_only=False, vector=False,
                                      paired_exp=False, head_pair=False):
    return _packed_attention(q, swa, main, indices, sink, scale, lengths)


def _packed_attention_ordered_cache_lengths(q, swa, main, indices, sink, scale, lengths,
                                            completion, compressed_completion,
                                            valid_only=False, vector=False,
                                            paired_exp=False, head_pair=False):
    return _packed_attention(q, swa, main, indices, sink, scale, lengths)


_MHC_COPIES = 4
_MHC_EPS = 1e-6
_MHC_ITERATIONS = 20


def _mhc_gates_f32(projection, rrms, scale, base):
    """The mHC gate: two sigmoid paths plus a Sinkhorn-normalised 4x4 combination.

    The unfused branch next to the call site is the specification, and ``copies``,
    ``hc_eps`` and the Sinkhorn iteration count are **fixed by the guard that selects this
    op** (4, 1e-6, 20), not parameters:

        mixes = projection * rrms
        pre  = sigmoid(mixes[:, :4]  * scale[0] + base[:4])  + eps
        post = sigmoid(mixes[:, 4:8] * scale[1] + base[4:8]) * 2.0
        comb = softmax(mixes[:, 8:].reshape(-1,4,4) * scale[2]
                       + base[8:].reshape(1,4,4), -1) + eps
        comb = sinkhorn(comb)                      # 20 alternating normalisations
        gates = cat((pre, post, comb.reshape(-1, 16)))

    Three details are load-bearing.  ``post`` is **doubled** while ``pre`` is not.  ``eps``
    is added *after* the sigmoid and the softmax, not inside them.  And the Sinkhorn loop
    runs the column normalisation **once before** the iteration and then column-then-row 19
    times — the code says exactly that, and starting the loop from the top would normalise
    one axis an extra time.

    The caller splits the result back apart at offsets 0, 4 and 8, so the column order is
    part of the contract.
    """
    mixes = projection.float() * rrms.float()
    copies, eps = _MHC_COPIES, _MHC_EPS
    pre = torch.sigmoid(mixes[:, :copies] * scale[0] + base[:copies]) + eps
    post = torch.sigmoid(mixes[:, copies : 2 * copies] * scale[1] + base[copies : 2 * copies]) * 2.0
    comb = mixes[:, 2 * copies :].reshape(-1, copies, copies) * scale[2]
    comb = torch.softmax(comb + base[2 * copies :].reshape(1, copies, copies), -1) + eps
    # Column normalisation once, then column-then-row for the remaining iterations.
    comb = comb / (comb.sum(-2, keepdim=True) + eps)
    for _ in range(_MHC_ITERATIONS - 1):
        comb = comb / (comb.sum(-1, keepdim=True) + eps)
        comb = comb / (comb.sum(-2, keepdim=True) + eps)
    return torch.cat((pre, post, comb.reshape(-1, copies * copies)), dim=1)


def _moe_apply(x, ids, router, w13, w2, out_dtype=torch.bfloat16):
    """Gate/up, SiLU, down, weighted sum — the body shared by every prepared MoE.

    ``w13`` is ``[experts, K, 2I]`` and ``w2`` is ``[experts, I, K]``.  **The gate is the
    first half of the w13 output and up is the second**, which is the ordering the
    shared-expert path also uses; the ``2I`` width is what fixes that split.
    """
    if x.dim() != 2 or ids.shape[0] != x.shape[0] or router.shape != ids.shape:
        raise ValueError("prepared MoE expects x [tokens, K] and ids/router [tokens, topk]")
    tokens, topk = ids.shape
    k, doubled = w13.shape[1], w13.shape[2]
    inter = doubled // 2
    if w2.shape[1] != inter or w2.shape[2] != k:
        raise ValueError(
            f"w13 {tuple(w13.shape)} and w2 {tuple(w2.shape)} do not satisfy N13=2*K2, N2=K"
        )
    out = torch.zeros((tokens, k), dtype=torch.float32, device=x.device)
    xf = x.float()
    for t in range(tokens):
        for slot in range(topk):
            expert = int(ids[t, slot])
            if not 0 <= expert < w13.shape[0]:
                raise ValueError(f"route ({t},{slot}) names expert {expert} out of range")
            projected = xf[t] @ w13[expert].float()
            gate, up = projected[:inter], projected[inter:]
            middle = torch.nn.functional.silu(gate) * up
            out[t] += float(router[t, slot]) * (middle @ w2[expert].float())
    return out.to(out_dtype)


def _mxfp4_moe_bf16(x, ids, router, q13, q2, s13, s2, lookup, normal: bool = False):
    """Prepared MoE over **K128**-layout MXFP4 experts.

    The three registered names — ``mxfp4_prepared_moe_bf16``, ``mxfp4_k128_moe_bf16`` and
    ``mxfp4_n512_moe_bf16`` — have identical signatures and the call site selects between
    them purely on tiling flags, so they are one computation and share this body.

    The difference from ``expert_n256_moe_bf16`` is the **weight layout, not the arithmetic**:
    K128 stores ``[N/128, (K/2)*64]`` and ``[N/128, (K/32)*128]`` per expert and inverts with
    ``restore_q16``/``restore_s16``, where N256 packs two 128-row halves together and inverts
    with the ``restore_n256_*`` pair.  Both then decode through the same MXFP4 arithmetic, so
    ``mxfp4.restore_expert_weight`` already expresses the K128 path and is reused rather than
    reimplemented.

    ``restore_expert_weight`` returns ``[N, K]``, and ``N`` is each weight's **output** width:
    ``[2I, K]`` for w13 and ``[K, I]`` for w2.  The shared body indexes them as ``[K, 2I]`` and
    ``[I, K]``, so **both** are transposed.
    """
    import numpy as np

    from sglang.srt.hardware_backend.hpu.dsv4.mxfp4 import restore_expert_weight

    experts = q13.shape[0]
    if q2.shape[0] != experts or s13.shape[0] != experts or s2.shape[0] != experts:
        raise ValueError("mxfp4 MoE weights must agree on the expert count")
    w13 = []
    w2 = []
    for e in range(experts):
        # restore_expert_weight returns [N, K] where N is the weight's output width.  For w13
        # that is [2I, K] and for w2 it is [K, I], so BOTH need transposing to the [K, 2I] and
        # [I, K] that _moe_apply indexes.  Only w13 being transposed here was a bug: w2 came
        # back [K, I] and would have been multiplied against a [I] vector on the wrong axis.
        first = restore_expert_weight(q13[e].cpu().numpy(), s13[e].cpu().numpy())   # [2I, K]
        down = restore_expert_weight(q2[e].cpu().numpy(), s2[e].cpu().numpy())      # [K, I]
        w13.append(
            torch.from_numpy(np.ascontiguousarray(first))
            .to(device=x.device, dtype=torch.bfloat16)
            .transpose(0, 1)                                                        # [K, 2I]
        )
        w2.append(
            torch.from_numpy(np.ascontiguousarray(down))
            .to(device=x.device, dtype=torch.bfloat16)
            .transpose(0, 1)                                                        # [I, K]
        )
    return _moe_apply(
        x, ids, router, torch.stack(w13), torch.stack(w2)
    )


def _head_reduce(raw_scores, weights, visible):
    """ReLU, per-head weight, reduce heads, mask invisible columns.

    Shared by ``index_reduce_bf16`` and ``prefill_index_scores``, which differ only in how
    ``visible`` is derived — the decode form masks past ``(position + 1) // ratio``, while the
    prefill form masks explicit source rows.

    **The BF16 boundary placement is inferred, not read**, and the reading has changed once.
    The source says the kernel fuses "the following ReLU, per-head weight, and the two
    checkpoint BF16 shard boundaries into one TPC pass".  Read as two sequential stages that
    implies a rounding between the ReLU and the weight; read as **two TP shards** it implies
    one boundary per shard and none in between, which is the reading adopted here — the shard
    interpretation fits "checkpoint ... shard" and fits that a BF16 narrowing between a ReLU
    and a scale would be an odd thing to do.  Either way this is not settled by the source.

    ``-inf`` past the visible row is stated explicitly in the source comment and is applied
    after the reduction, so an invisible column cannot contribute through its neighbours.
    """
    # raw_scores arrives BF16 (an einsum over BF16 operands), so widening to FP32 is exact
    # and the ONLY rounding is the single narrowing at the end.  An earlier version wrote
    # `raw.to(torch.bfloat16).float()` before the ReLU, which implied a boundary there as
    # well; re-reading the source comment changed that reading - "the two checkpoint BF16
    # shard boundaries" most plausibly means one per TP shard, not two sequential stages, so
    # the ReLU and the per-head weight sit before the only boundary rather than between two.
    rectified = torch.relu(raw_scores.float())
    # TWO BF16 boundaries, one per TP shard.  The source is explicit: "Reproduce the
    # checkpoint's two BF16 TP-shard sum boundaries on MME", and the docstring calls them
    # "two BF16 shard-sum boundaries".  The head dimension is split across the two shards,
    # each shard sums its own heads and narrows THAT SUM to BF16, and only then are the two
    # partials added.
    #
    # An earlier version summed every head in FP32 and narrowed once.  That is one boundary,
    # not two, and it is wrong in the last bits for any head count above one per shard - while
    # being indistinguishable at a glance, because both produce the same shape and dtype.
    shard = weights.shape[1] // 2
    if shard == 0:
        reduced = (rectified * weights.float().unsqueeze(-1)).sum(1).to(torch.bfloat16)
    else:
        weighted = rectified * weights.float().unsqueeze(-1)
        first = weighted[:, :shard].sum(1).to(torch.bfloat16)
        second = weighted[:, shard:].sum(1).to(torch.bfloat16)
        reduced = (first.float() + second.float()).to(torch.bfloat16)
    return reduced.masked_fill(~visible, -torch.inf)


def _index_reduce_bf16(raw_scores, weights, positions, ratio):
    columns = raw_scores.shape[-1]
    visible = torch.arange(columns, device=raw_scores.device)[None, :] < (
        (positions + 1) // ratio
    ).unsqueeze(-1)
    return _head_reduce(raw_scores, weights, visible)


def _prefill_index_scores(query, weights, keys, positions, rows, ratio):
    # The keys are SHARED across the batch, not per-request: the source is
    # ``einsum("bhd,nd->bhn", query, decoded_keys)`` with 2-D keys, and the prefill caller
    # builds them by feeding index_keys a single flattened row vector.  An earlier version
    # used "bhd,bnd->bhn" with 3-D keys, which broadcasts a per-request key set that the
    # contract does not have - it would have worked for a one-request batch and been wrong
    # for every other, which is the batch ambiguity this docstring previously recorded as
    # unresolved.
    raw = torch.einsum("bhd,nd->bhn", query.float(), keys.float())
    count = ((positions + 1) // ratio).unsqueeze(-1)
    visible = (rows >= 0) & (rows < count)
    return _head_reduce(raw, weights, visible)


def _k128_experts(q, s, device):
    """Dequantize a K128 expert table to BF16 ``[experts, N, K]``.

    ``restore_expert_weight`` already inverts the K128 lane layout and decodes the MXFP4
    values, so the loop here only stacks the result.  N is the transposed output width, which
    is why callers index ``[e]`` and multiply on the right.
    """
    import numpy as np

    from sglang.srt.hardware_backend.hpu.dsv4.mxfp4 import restore_expert_weight

    out = []
    for e in range(q.shape[0]):
        decoded = restore_expert_weight(q[e].cpu().numpy(), s[e].cpu().numpy())
        out.append(
            torch.from_numpy(np.ascontiguousarray(decoded)).to(device=device, dtype=torch.bfloat16)
        )
    return torch.stack(out)


def _indexed_fc1(value, ids, q13, s13, lookup, normal: bool = False):
    """Gathered gate/up projection: one BF16 GEMM per route, no decoded-weight tensor.

    The call site fixes the shape: ``gate_up[..., :intermediate]`` is the gate and the rest is
    up, and that result is combined with ``routing.unsqueeze(-1)`` where routing is
    ``[tokens, topk]`` — so **the output is ``[tokens, topk, 2I]``**, one row per route, and
    the topk axis is the six routed experts rather than a reduction axis.

    ``w13`` dequantizes to ``[2I, K]``, so ``value[t] @ w13[e].T`` gives ``[2I]``.
    """
    if value.dim() != 2 or ids.shape[0] != value.shape[0]:
        raise ValueError("indexed_fc1 expects value [tokens, K] and ids [tokens, topk]")
    tokens, topk = ids.shape
    w13 = _k128_experts(q13, s13, value.device)                 # [E, 2I, K]
    out = torch.empty((tokens, topk, w13.shape[1]), dtype=torch.bfloat16, device=value.device)
    xf = value.float()
    for t in range(tokens):
        for slot in range(topk):
            expert = int(ids[t, slot])
            if not 0 <= expert < w13.shape[0]:
                raise ValueError(f"route ({t},{slot}) names expert {expert} out of range")
            # w13 is [2I, K] -- output width first -- so the transpose is required:
            # [K] @ [2I, K] does not multiply, and taking the squared case silently
            # would compute the wrong pairing.
            out[t, slot] = (xf[t] @ w13[expert].float().T).to(torch.bfloat16)
    return out


def _indexed_fc2(value, ids, q2, s2, lookup, normal: bool = False):
    """Gathered down projection: ``[tokens, topk, I]`` to ``[tokens, topk, K]``.

    The caller sums ``down[:, expert]`` over the six routes in FP32, so this must return the
    **per-route** result rather than a pre-reduced one — the reduction is the caller's, and it
    keeps the six contributions separate so their order is theirs to choose.

    ``w2`` dequantizes to ``[K, I]``, so ``routed[t, slot] @ w2[e].T`` gives ``[K]``.
    """
    if value.dim() != 3 or ids.shape[0] != value.shape[0]:
        raise ValueError("indexed_fc2 expects value [tokens, topk, I] and ids [tokens, topk]")
    tokens, topk, _ = value.shape
    w2 = _k128_experts(q2, s2, value.device)                    # [E, K, I]
    out = torch.empty((tokens, topk, w2.shape[1]), dtype=torch.bfloat16, device=value.device)
    for t in range(tokens):
        for slot in range(topk):
            expert = int(ids[t, slot])
            if not 0 <= expert < w2.shape[0]:
                raise ValueError(f"route ({t},{slot}) names expert {expert} out of range")
            # w2 is [K, I], same orientation rule as w13.
            out[t, slot] = (value[t, slot].float() @ w2[expert].float().T).to(torch.bfloat16)
    return out


def _kv_norm_rope_bf16(value, weight, positions, phase, epsilon):
    """BF16 RMSNorm then rotary, for the KV path where nothing reads in between.

    The unfused branch below the call site is exactly this composition —
    ``self._rope(norm(value, weight, eps), positions)`` — and the source comment states the
    property that makes fusing it legal: *"KV has no consumer between its BF16 RMSNorm
    boundary and RoPE.  The compound TPC kernel preserves that boundary bit-for-bit."*

    **The narrow between the two steps is that boundary**, so it is kept: ``_attention_norm``
    returns the input dtype and ``_rope_bf16`` reads that.  Composing in FP32 would be a
    different computation rather than a tighter one, which is the same distinction recorded
    for ``q_projection_rope`` and ``final_collapse_norm``.

    ``phase`` arrives flattened as ``[rows, 2 * pairs]`` and ``_rope_bf16`` reshapes it, so the
    two entry points agree on the table form.
    """
    return _rope_bf16(_attention_norm(value, weight, epsilon), positions, phase, inverse=False)


def _prefill_weight_bf16(ids, q16, s16, lookup, normal: bool = False,
                         discard_empty: bool = False):
    """Dequantize N256 experts to BF16, with a fast-path flag set.

    The unfused branch beside the call site is **``expert_n256_bf16_gaudi2`` itself**:

        if envs.VLLM_HPU_DSV41_PREFILL_FAST_DEQUANT:
            return prefill_weight_bf16(expert_ids, q16, s16, lookup, normal_scales, ...)
        return expert_n256_bf16_gaudi2(expert_ids, q16, s16, lookup, normal_scales)

    So this is that op with two scheduling flags, not a different computation, and it reuses
    the body rather than restating the decode.

    ``discard_empty`` is **accepted and not acted on**: it asks the kernel to skip experts that
    no route selected, which is a work-skipping optimisation rather than a numerical one.
    Decoding those experts and letting the caller weight them by zero costs time and produces
    the same result, so the flag changes nothing observable.  Recorded rather than silently
    ignored, in the same way the completion fences are.
    """
    return _expert_n256_bf16(ids, q16, s16, lookup, normal)


# --- SWA KV codec -----------------------------------------------------------
#
# `_pack_swa_torch`/`unpack_swa` are the plain-torch statement of this codec, so the pack is
# a transcription.  Group 32, an E4M3 payload and an E8M0 scale per group, giving a row of
# `width + width/32` bytes -- 528 for a 512-wide row, which is the `* 33 // 32` the caller
# uses.

_SWA_GROUP = 32
_SWA_MAXIMUM = 448.0


def _pack_swa(value):
    """Pack a BF16 row to E4M3 payload plus one E8M0 scale per 32 elements.

    ``clamp_min(1e-4)`` on the group maximum is what keeps a zero group from producing
    ``log2(0)``; the scale is then the smallest power of two that keeps the scaled magnitude
    inside the E4M3 range, and the sign is reapplied per element after the payload is encoded
    so a negative zero survives.
    """
    groups = value.float().unflatten(-1, (-1, _SWA_GROUP))
    maximum = groups.abs().amax(-1).clamp_min(1e-4)
    exponent = torch.ceil(torch.log2(maximum / _SWA_MAXIMUM))
    scale = torch.exp2(exponent)
    packed = _e4m3_encode(groups / scale.unsqueeze(-1)).flatten(-2)
    packed = (packed & 127) | (_sign_bit(value).to(torch.uint8) << 7)
    return torch.cat((packed, (exponent + 127).to(torch.uint8)), dim=-1)


def _unpack_swa(packed, width):
    """Inverse of :func:`_pack_swa` over the original row width."""
    values = _e4m3_decode(packed[..., :width]).unflatten(-1, (-1, _SWA_GROUP))
    scales = _ue8m0_decode(packed[..., width : width + width // _SWA_GROUP])
    return (values * scales.unsqueeze(-1)).flatten(-2).to(torch.bfloat16)


def _swa_pack(value):
    return _pack_swa(value.reshape(-1, value.shape[-1])).reshape(
        *value.shape[:-1], value.shape[-1] + value.shape[-1] // _SWA_GROUP
    )


def _swa_marker(tensor):
    """A trivially-complete device marker, the shape every write op returns.

    1Cat's write ops return an HPU **completion fence**, and the call site assigns it to a
    variable named `completion`.  Returning the packed bytes instead - which an earlier
    version of these three did - hands the caller KV data where it expects a fence.  This
    implementation writes synchronously, so a satisfied marker is the honest equivalent; the
    same substitution is recorded for the FP4 writes and `state_rows_read`.
    """
    return torch.zeros(1, dtype=torch.int32, device=tensor.device)


def _swa_pack_write(cache, value, position):
    """Write the packed rows into the SWA cache and return a completion marker."""
    packed = _swa_pack(value)
    cache.index_copy_(0, position.long().reshape(-1), packed)
    return _swa_marker(cache)


def _swa_decoded_write(cache, value, position, decoded, offset):
    """Write the packed rows and mirror an unpacked copy at ``offset`` in ``decoded``.

    The decoded mirror is the **unpacking of what was written**, so it agrees with the cache
    bit for bit rather than through a second encode — the same choice made for the FP4 writes.
    ``offset`` is where this layer's slice of the shared decoded buffer begins.
    """
    packed = _swa_pack(value)
    slots = position.long().reshape(-1)
    cache.index_copy_(0, slots, packed)
    rows = _unpack_swa(packed, value.shape[-1])
    decoded.index_copy_(0, slots + int(offset), rows)
    return _swa_marker(cache)


def _swa_paged_decoded_write(cache, value, packed_positions, decoded_positions, decoded, offset):
    """As :func:`_swa_decoded_write`, with the two destinations indexed separately."""
    packed = _swa_pack(value)
    cache.index_copy_(0, packed_positions.long().reshape(-1), packed)
    decoded.index_copy_(
        0, decoded_positions.long().reshape(-1) + int(offset), _unpack_swa(packed, value.shape[-1])
    )
    return _swa_marker(cache)


def _swa_pack_write_ordered(cache, value, position):
    """Non-mutating form: returns the packed rows, leaving ``cache`` clean.

    Unlike the mutating writes this returns the VALUE rather than a marker, because a
    non-mutating op has nothing to fence.  No caller was found for it in the Python, so this
    is the reading its name supports rather than one the call site confirms.
    """
    packed = _swa_pack(value)
    # Return the packed rows, as the docstring and the `_ordered` naming both imply.  The first
    # version returned the cloned cache instead - a tensor of the same dtype and almost the same
    # shape, so nothing errored; the test caught it only because it compares values.
    return packed


def _swa_decoded_ordered(cache, value, position, decoded, offset):
    out_c = cache.clone()
    out_d = decoded.clone()
    packed = _swa_pack(value)
    slots = position.long().reshape(-1)
    out_c.index_copy_(0, slots, packed)
    out_d.index_copy_(0, slots + int(offset), _unpack_swa(packed, value.shape[-1]))
    return packed


def _swa_paged_decoded_ordered(cache, value, packed_positions, decoded_positions, decoded, offset):
    out_c = cache.clone()
    out_d = decoded.clone()
    packed = _swa_pack(value)
    out_c.index_copy_(0, packed_positions.long().reshape(-1), packed)
    out_d.index_copy_(
        0, decoded_positions.long().reshape(-1) + int(offset), _unpack_swa(packed, value.shape[-1])
    )
    return packed


def _quant_roundtrip_bf16(value):
    """Pack and immediately unpack through the SWA codec.

    The unfused branch in ``quantize_activation`` is
    ``unpack_swa(pack_swa(value), value.shape[-1])`` — **not** a floating-point quantiser, as
    the name suggests.  It exists so a caller can see what the KV codec costs, so this is the
    SWA round trip and nothing else.

    The two registered names differ only in width: the wide form serves the two B16 lanes of the
    B32 pipeline and is selected when the token-row count reaches 16.
    """
    width = value.shape[-1]
    packed = _pack_swa(value.reshape(-1, width))
    return _unpack_swa(packed, width).reshape(value.shape)


def _router_select(scores, bias, bias_vl, image_mask, topk: int = 6):
    """Ordered top-k routing: add the per-image bias, take the ids, renormalise.

    The unfused branch is the specification, and three details in it are contract rather than
    incidental:

        bias    = where(image_mask.unsqueeze(-1), bias_vl, bias)
        ids     = topk(scores + bias, 6, dim=-1, sorted=True).indices
        routing = scores.gather(1, ids)
        routing = routing / (routing.sum(-1, keepdim=True) + 1e-20) * 1.5

    **The bias is used for SELECTION and not for the returned weights** — `routing` gathers
    from `scores`, not from `scores + bias`.  Using the biased values would look reasonable and
    would change every routing weight.

    **`sorted=True` and the tie order are part of the contract**: the source comment records
    that falling through to `torch.topk` on the large-M path "changes the parent's tie/order
    contract and was the cause of the long-prompt output divergence".  This reproduces
    `torch.topk` with `sorted=True` rather than any equivalent-with-different-ties ranking.

    The `1e-20` guards an all-zero row; the `* 1.5` is the scale the parent applies.
    """
    combined = scores + torch.where(image_mask.unsqueeze(-1), bias_vl, bias)
    ids = torch.topk(combined, topk, dim=-1, sorted=True).indices
    routing = scores.gather(1, ids)
    routing = routing / (routing.sum(-1, keepdim=True) + 1e-20) * 1.5
    return ids.int(), routing


def _router_top6(scores, bias, bias_vl, image_mask):
    """Routing from already-computed scores."""
    return _router_select(scores, bias, bias_vl, image_mask)


def _router_logits_top6(gate_logits, bias, bias_vl, image_mask):
    """Routing from raw gate logits, computing ``softplus(x).sqrt()`` natively.

    The score transform is **BF16 gate to FP32 score, bit for bit**: the source says the fused
    path "preserv[es] the stock BF16-gate -> FP32-score result bit for bit", so the softplus and
    the square root are taken in FP32 and not narrowed in between.
    """
    scores = torch.nn.functional.softplus(gate_logits.float()).sqrt()
    return _router_select(scores, bias, bias_vl, image_mask)






def _selected_mla_mme(query, cache, indices, sink, scale, lengths):
    """MLA attention where the row list is the whole ``cache``.

    The single-cache counterpart of ``packed_attention``: there is no separate SWA/Main split
    and no ``row_ids`` intermediate, so ``indices`` address ``cache`` directly.  Implemented by
    passing the cache as the short-window half and an empty long half, which is exactly that
    arrangement - ``_packed_attention`` already builds the row list as ``cat(swa, main)``.
    """
    empty = cache[:0]
    return _packed_attention(query, cache, empty, indices, sink, scale, lengths)


def _paged_mla_mme(query, swa, main, row_ids, indices, sink, scale, lengths):
    """Identical to ``batch_paged_mla_mme``; the two names differ by call site, not contract.

    Same eight arguments in the same order, so this reuses the body rather than restating it.
    """
    return _batch_mla_mme(query, swa, main, row_ids, indices, sink, scale, lengths)


def _ffn_norm_quant(value, weight, epsilon):
    """Normalize and quantize an activation, returning all three results.

    The call site unpacks exactly three values - ``normalized, quantized, activation_scale`` -
    and passes ``normalized`` on to the MoE while the other two feed the FP8 path.  **The norm
    is returned as well as consumed**, which is why this is a three-output op rather than a
    quantise that happens to normalise first.

    Both halves are already verified: ``_attention_norm`` for the first output and
    ``_dynamic_quant`` for the other two, which returns an FP8 tensor and one FP32 scale per
    row in the layout 1Cat's callers expect.
    """
    normalized = _attention_norm(value, weight, epsilon)
    quantized, activation_scale = _dynamic_quant(normalized)
    return normalized, quantized, activation_scale


def _route_pack(x, sx, ids, route, inverse):
    """Scatter each route's activation, scale, expert id and weight into sorted order.

    Derived from the TPC kernel, which is 23 lines and leaves nothing to infer:

        for original in range(routes):
            expert = ids[original]
            sorted = inverse[original]
            token  = original // 6
            experts[sorted]      = expert
            scales[0, 0, sorted] = sx[0, token]
            weights[0, sorted, 0] = route[original]
            packed[:, 0, sorted]  = x[:, token]

    So `inverse` is a **scatter destination**, `original // 6` maps a route back to its token,
    and the four outputs are the same route-indexed row in four forms.  The activation column is
    copied whole - the kernel walks `column` in steps of 256 only because TPC works in blocks of
    256 bytes, not because it is a partial copy.

    Shapes come from the host glue, which enforces them before the kernel runs: ``packed`` is
    ``[h, 1, routes]``, ``scales`` ``[1, 1, routes]``, ``experts`` ``[routes, 1, 1]`` and
    ``weights`` ``[1, routes, 1]``, with ``routes % 6 == 0`` and ``h % 256 == 0``.

    **This op was refused for two rounds as having outputs "whose meaning appears only in how
    `reused_n256_fp8` consumes them".**  That was wrong: the meaning is in the kernel, and the
    kernel was in the tree.  The mistake was reading only the `pytorch/` schema wrappers and the
    Python fallback - not the `host/` glue or `kernels/` source, which declare the types, the
    shapes and the arithmetic explicitly.
    """
    routes = inverse.numel()
    if ids.numel() != routes or route.numel() != routes:
        raise ValueError("route_pack: ids, route and inverse must all have one entry per route")
    if routes % 6:
        raise ValueError(f"route_pack: {routes} routes is not a multiple of 6")
    token = torch.arange(routes, device=x.device) // 6
    destination = inverse.long().reshape(-1)
    hidden = x.shape[0]

    packed = torch.zeros((hidden, 1, routes), dtype=x.dtype, device=x.device)
    packed[:, 0, destination] = x[:, token]
    scales = torch.zeros((1, 1, routes), dtype=sx.dtype, device=x.device)
    scales[0, 0, destination] = sx.reshape(-1)[token]
    experts = torch.zeros((routes, 1, 1), dtype=ids.dtype, device=x.device)
    experts[destination, 0, 0] = ids.reshape(-1)
    weights = torch.zeros((1, routes, 1), dtype=route.dtype, device=x.device)
    weights[0, destination, 0] = route.reshape(-1)
    return packed, scales, experts, weights


def _reused_n256_fp8(x, sx, ids, route, q13, q2, s13, s2, lookup, channel13, channel2):
    """`grouped_n256_fp8` restricted to one row per route.

    The two names share one C++ wrapper and differ by a single template argument; the only
    behavioural difference is a check the reuse form adds:

        TORCH_CHECK(!Reuse || x.size(1) == 1, "Reused route graph requires one row per route");

    and the output shape comes from the same ``shape(stack)`` helper, so they agree on geometry.
    The operand contract is also shared and worth recording because it is stricter than the
    signature suggests: ``x`` must be FP8, ``sx`` and ``route`` F32, ``ids`` I32, the four weight
    planes int16, and ``lookup``/``channel13``/``channel2`` BF16.

    **This op was refused by inheritance** - it only appeared in the refusal table because its
    inputs were `route_pack`'s outputs, and `route_pack` turned out to be implementable.  Reading
    the wrapper shows the op never needed anything from `route_pack` at all beyond shapes.
    """
    if x.dim() != 3 or x.shape[1] != 1:
        raise ValueError(f"reused_n256_fp8 requires one row per route, got x{tuple(x.shape)}")
    return _grouped_n256_fp8(x, sx, ids, route, q13, q2, s13, s2, lookup, channel13, channel2)


def _mla_mme_rows(rows: int):
    """The row-batched decode MLA for ``rows`` step rows: row ``b`` is ``_mla_mme_full`` on its own tensors (515)."""

    def body(*args):
        sink, scale, swa_offset, main_rows, prefix_rows = args[7 * rows:]
        return torch.cat([
            _mla_mme_full(*args[7 * b:7 * b + 4], sink, scale, *args[7 * b + 4:7 * b + 7], swa_offset, main_rows, prefix_rows)
            for b in range(rows)
        ], 0)

    return body


def _mla_rows_schemas():
    """One op per step row count 2..6: seven tensors a row, then sink, scale and the three cache integers (515)."""
    per_row = "Tensor q{r}, Tensor swa{r}, Tensor main{r}, Tensor indices{r}, Tensor lengths{r}, Tensor swa_completion{r}, Tensor main_completion{r}"
    return tuple(
        (f"custom_deepseek_v41_mla_mme_rows{rows}_gaudi2",
         ", ".join(per_row.format(r=r) for r in range(rows)) + ", Tensor sink, Tensor scale, int swa_offset, int main_rows, int prefix_rows",
         _mla_mme_rows(rows))
        for rows in range(2, 7)
    )


def _mla_mme_full(q, swa, main, indices, sink, scale, lengths,
                  swa_completion, main_completion, swa_offset, main_rows, prefix_rows):
    """MLA attention over a *slice* of the SWA cache followed by the main rows.

    The three trailing integers are the whole of what was previously refused as opaque, and the
    kernel states both:

        const int sequence_length = 512 + main_rows;   // rows = prefix + main
        kv_coords[1] = swa_offset + kv_index;          // offset shifts the key index

    So the row list is ``swa[swa_offset : swa_offset + prefix_rows]`` followed by
    ``main[:main_rows]``, and the offset is applied by slicing rather than by shifting each
    index - equivalent here because every index into the SWA half is itself offset.

    ``mla_bf16_pv`` shares this schema exactly, so one body serves both names; the difference is
    which precision path the kernel takes for the P@V product, which does not change the
    arithmetic this composition expresses.

    The two completion tensors are accepted and not consulted, as recorded for every other fence
    in this tree: the writes here are synchronous.
    """
    prefix = swa[swa_offset : swa_offset + prefix_rows]
    if prefix.shape[0] != prefix_rows:
        raise ValueError(
            f"mla_mme: swa has {swa.shape[0]} rows, cannot take {prefix_rows} from offset {swa_offset}"
        )
    return _packed_attention(q, prefix, main[:main_rows], indices, sink, scale, lengths)


def _decoded_attn_block(value, *rest):
    """The blocked-exponential form of :func:`_decoded_attn_bf16`.

    Same schema, same ``512 + main_rows`` row list, same three outputs.  The only difference is
    the softmax: this variant includes ``deepseek_v41_attention_block_exp.h``, which computes an
    **online** softmax - a running maximum and a running sum updated over blocks of 64 - rather
    than materialising the row and reducing it.

    Online softmax is the same function as softmax, so the two ops agree up to floating-point
    rounding, and this reuses the plain body rather than restating the recurrence.  **That is a
    recorded substitution, not a reproduction:** a kernel that rescales by block will not match a
    single-pass reduction bit for bit, and this implementation takes the single-pass route.

    The refusal here said the row list was unknown; it is the same as the plain form, and what
    actually differs is the softmax's evaluation order - which is a fact about the header, not
    about the op's contract.
    """
    return _decoded_attn_bf16(value, *rest)


def _decoded_attn_bf16(q, swa, main, indices, sink, scale, lengths,
                       swa_completion, main_completion, offset, main_rows):
    """The three-output form: attention, per-row max logit, and log-sum-exp.

    Same row list as ``mla_mme_full`` with the prefix fixed at **512** - the kernel writes
    ``512 + main_rows`` as a literal rather than taking a ``prefix_rows`` argument, which is the
    only structural difference between the two schemas.

    The call site binds the tuple to a single name, which is why the op read as single-output and
    its return as unguessable.  ``max_logits`` and ``softmax_lse`` are the attention
    intermediates: the row maximum over the key axis and the log of the summed exponentials,
    both taken before the sink is folded in.
    """
    prefix = swa[offset : offset + 512]
    if prefix.shape[0] != 512:
        raise ValueError(f"decoded_attn: swa has {swa.shape[0]} rows, need 512 from offset {offset}")
    rows = main[:main_rows]
    output = _packed_attention(q, prefix, rows, indices, sink, scale, lengths)
    tokens, heads, width = q.shape
    keys = main_rows
    if keys == 0:
        raise ValueError("decoded_attn needs at least one main row to define a log-sum-exp")
    logits = torch.einsum("thd,kd->thk", q.float(), rows.float()) * scale.float()
    max_logits = logits.max(-1).values
    softmax_lse = torch.logsumexp(logits, dim=-1)
    return output, max_logits.to(torch.float32), softmax_lse.to(torch.float32)


def _expert_n256_fp8(ids, q16, s16, lookup, normal: bool = True):
    """Dequantize N256 experts to **E4M3**, leaving the channel scaling to the caller.

    The kernel is two lines of preprocessor:

        #define DSV41_N256_FP8 1
        #include "deepseek_v41_expert_n256.h"

    - the **same header** as ``expert_n256_bf16``, with the FP8 flag set instead of cleared - and
    the schema is identical too.  So the decode is the one already implemented, and the only
    difference is the output encoding.

    **The channel scale is applied by the consumer, not here**, which is what made this look
    unimplementable: the refusal said the op "never receives the scale it would encode with".
    That is true and it is the point - ``fp8_gemm_v2`` multiplies by a per-channel factor after
    reading E4M3 bytes, so the bytes must be produced unscaled.  Encoding with a scale here would
    double-apply it.

    ``normal`` defaults to True here, matching the registered schema rather than the BF16
    entry point.
    """
    weights = _expert_n256_bf16(ids, q16, s16, lookup, normal)
    # _e4m3_encode returns uint8 codes.  The op's consumers take an FP8 tensor - fp8_gemm_v2 reads
    # it as one - so the same storage is reinterpreted rather than cast.
    return _e4m3_encode(weights.float()).view(torch.float8_e4m3fn)


def _control_gemv_rrms(input, weight, epsilon):
    """Control projection and reciprocal RMS in one tensor, sharing one input scan.

    The kernel's header comment states the contract and the last two stores confirm it:

        output[row, token]  for row in 0..23   -> the control projection
        output[24, token]                      -> positive_rsqrt(mean_square + epsilon)

    So the output is FP32 ``[25, tokens]``: **both values in one tensor, with the reciprocal RMS
    as row 24**. The refusal said "which of projection/rrms the output carries is not stated",
    and it carries both - which is why a single-output schema looked like a contradiction.

    The shared scan is the point of the op: work point zero accumulates the sum of squares while
    every work point computes its own projection row, so the 20,480-wide BF16 input is read once.
    ``inverse_width`` does not appear in the schema because it is fixed at ``1/20480``.

    Operands are ``[K, tokens]`` and ``[K, 24]`` - note the weight is **transposed** relative to
    ``F.linear``, whose ``[24, K]`` layout the Python caller would suggest.
    """
    k, tokens = input.shape
    if k != 20480:
        raise ValueError(f"control_gemv_rrms expects 20480 input rows, got {k}")
    if weight.shape != (k, 24):
        raise ValueError(f"control_gemv_rrms expects weight [20480, 24], got {tuple(weight.shape)}")
    x = input.float()
    projected = weight.float().T @ x                       # [24, tokens]
    mean_square = x.pow(2).sum(0) / k                      # inverse_width == 1 / 20480
    rrms = torch.rsqrt(mean_square + epsilon).unsqueeze(0)  # [1, tokens]
    return torch.cat((projected, rrms), dim=0).to(torch.float32)


def _c1_indices(position, compressed, ratio):
    """The C1 index view: a 128-entry sliding window, then the published blocks offset by 512.

    The kernel is short enough to read as the specification:

        if (offset < 128) {
            window = lane + offset + position - 127;   // position-127 .. position
            ids = window >= 0 ? window : -1;
        } else {
            published = compressed[offset - 128];      // the Full/Reindex publication
            ids = published >= 0 ? published + 512 : -1;
        }
        if (block == 0)
            lengths[0] = 128 + (ratio == 2 ? (position + 1) >> 1
                            : ratio ? position + 1 : 0);

    **So the window needs nothing beyond `position`.**  The refusal said it "builds a window from
    ``self.window`` / ``self.window_offsets``, which the op never receives" - but those are
    Python-side bookkeeping for the same sliding range, and the kernel derives it from `position`
    alone.  That is the one refusal of the twelve whose stated reason named a concrete missing
    input rather than a vague opacity, and even it was wrong.

    The `+ 512` on the published branch is the offset of the main cache past the 512-row SWA
    region; both branches write -1 for "no row", which is how the attention op skips them.
    """
    index = position.reshape(-1)
    if index.numel() != 1:
        raise ValueError("c1_indices expects a single position")
    value = int(index[0])
    window = torch.arange(128, device=position.device, dtype=torch.int32) + (value - 127)
    head = torch.where(window >= 0, window, torch.full_like(window, -1))
    published = compressed.reshape(-1).to(torch.int32)
    tail = torch.where(
        published >= 0, published + 512, torch.full_like(published, -1)
    )
    output = torch.cat((head, tail)).to(torch.int32)
    visible = (value + 1) >> 1 if ratio == 2 else (value + 1 if ratio else 0)
    lengths = torch.tensor([128 + visible], dtype=torch.int32, device=position.device)
    return output, lengths


def _prefill_permuted_bf16(ids, q16, s16, lookup):
    """N256 expert decode with a **slot-indexed** output instead of an expert-indexed one.

    The kernel writes ``destination = {row, group * 32, slot}`` while reading the source plane at
    ``{group * 2048, block, expert}`` with ``expert = ids[slot]`` - so the dequantised weight for
    the expert named by ``ids[slot]`` lands at slot ``slot``, and the output is ``[K, N, slots]``.

    ``_expert_n256_bf16`` already returns ``[slots, K, N]``, so the whole op is that decode with
    the slot axis moved to the end.  **There is no group-to-expert selection**, which is what the
    original refusal assumed: ``ids`` is one-dimensional per slot, and the ``[groups, rows]``
    shape in the Python is flattened to ``slots = groups * rows`` before the call.

    ``lookup`` is passed through for signature compatibility; the dequantisation does not consult
    it, matching ``expert_n256_bf16``.
    """
    if ids.numel() == 0:
        raise ValueError("prefill_permuted_bf16 needs at least one slot")
    # Decode EVERY block, then select per slot.  Passing `ids` straight in was wrong for two
    # reasons that agreed only by luck when slots happened to equal blocks: _expert_n256_bf16
    # requires exactly one id per block, and here `ids` is one per SLOT indexing into blocks.  The
    # docstring two paragraphs up states the slot contract (`expert = ids[slot]`), so this is the
    # reading it supports.
    blocks = torch.arange(q16.shape[0], dtype=torch.int64, device=ids.device)
    decoded = _expert_n256_bf16(blocks, q16, s16, lookup, False)   # [blocks, K, N]
    selected = decoded[ids.long().cpu().numpy()]                  # [slots, K, N]
    return selected.permute(1, 2, 0).contiguous()                 # [K, N, slots]


def _mla_selected_woa_wob(q, swa, main, selected, sink, scale,
                          swa_completion, main_completion, swa_offset, main_rows,
                          woa_weight, woa_channel_scale, positions, inverse_phase,
                          wob_weight, wob_channel_scale):
    """Attention over a selected 512-row prefix, then WoA, an inverse rotation, and WoB.

    The sixteen arguments decompose against ``mla_mme``'s twelve and the last open question is
    answered by the metadata check:

        selected.scalar_type() == at::kInt && selected.sizes() == {1, 512}

    So ``selected`` is a **fixed 512-entry selection vector**, not indices and lengths packed
    together - the prefix length is constant, which is why this schema has no ``lengths`` and no
    ``prefix_rows`` while ``mla_mme`` has both.

    The stages then are: attention over ``swa[swa_offset : swa_offset + 512]`` plus
    ``main[:main_rows]`` with ``selected`` as the index list; **WoA** as an FP8 projection with its
    channel scale; **an inverse rotation** using ``inverse_phase``; then **WoB** the same way as
    WoA.  The rotation between the two projections is what made the fusion look opaque - read as a
    linear chain it is four ordinary steps.

    Everything here is a composition of already-implemented pieces; the only new decision is that
    the attention lengths are the full 512, since a fixed-length prefix has no partial request.
    """
    prefix = swa[swa_offset : swa_offset + 512]
    if prefix.shape[0] != 512:
        raise ValueError(
            f"mla_selected_woa_wob: swa has {swa.shape[0]} rows, need 512 from {swa_offset}"
        )
    if selected.shape != (1, 512):
        raise ValueError(f"mla_selected_woa_wob: selected must be [1, 512], got {tuple(selected.shape)}")
    lengths = torch.full((q.shape[0],), 512, dtype=torch.int32, device=q.device)
    attended = _packed_attention(
        # `selected` is shared across queries here - the guard above requires [1, 512] - but
        # _batch_mla_mme requires one index row per query.  Passing it straight through made every
        # call raise "indices need one row per query", so the op could never have run.
        q, prefix, main[:main_rows], selected.repeat(q.shape[0], 1).contiguous(), sink, scale,
        lengths
    )
    projected = _dense_fp8(attended, woa_weight, woa_channel_scale)
    rotated = _rope_bf16(projected, positions, inverse_phase, inverse=True)
    return _dense_fp8(rotated, wob_weight, wob_channel_scale)


def _index_short_path(visible: int, blocks: bool) -> bool:
    """The branch both index ops take when the selection is the causal prefix itself."""
    if blocks:
        return (visible + 7) // 8 <= 2048
    return visible <= 512


def _index_threshold(scores, position, ratio, reindex, blocks):
    """Radix-select threshold, for requests whose selection is not the identity prefix.

    **Only the short-request case is implemented.**  For ``visible <= 512`` the kernel
    ``continue``s without writing ``metadata`` at all, so this raises rather than inventing a
    threshold - a caller reaching here on a long request needs the 16-round select over the
    monotone key encoding, which is documented in the inventory with the three places it is easy
    to get wrong.

    Returning an uninitialised or zeroed threshold would be worse than raising: ``index_emit``
    would consume it and produce a plausible, wrong selection.
    """
    visible = [(int(p) + 1) // ratio for p in position.reshape(-1)]
    long_requests = [i for i, v in enumerate(visible) if not _index_short_path(v, bool(blocks))]
    if long_requests:
        raise NotImplementedError(
            f"index_threshold: {len(long_requests)} request(s) need the radix select, which is "
            "not implemented. See the trap list in OP_INVENTORY.md."
        )
    return torch.zeros((50, len(visible)), dtype=torch.int32, device=scores.device)


def _index_emit(scores, position, candidates, metadata, ratio, reindex, blocks):
    """Emit the causal prefix for short requests; long requests need the threshold.

    The direct branch is the whole of the common decode case:

        visible = (position + 1) / ratio
        direct_limit = blocks ? (visible + 7) / 8 : visible
        ids = index < direct_limit ? index : -1

    so the selection is the identity prefix clamped by the device-valued visible length, and
    ``metadata`` is not consulted.  That is why ``block_scores`` and ``stats`` are described as
    placeholders on this path.
    """
    requests = scores.shape[1]
    width = 2048 if blocks else 512
    visible = [(int(p) + 1) // ratio for p in position.reshape(-1)]
    long_requests = [i for i, v in enumerate(visible) if not _index_short_path(v, bool(blocks))]
    if long_requests:
        raise NotImplementedError(
            f"index_emit: {len(long_requests)} request(s) need the threshold-based emission, "
            "which is not implemented."
        )
    index = torch.arange(width, device=scores.device, dtype=torch.int32).unsqueeze(-1)
    limits = torch.tensor(
        [(v + 7) // 8 if blocks else v for v in visible],
        dtype=torch.int32, device=scores.device,
    ).unsqueeze(0)
    return torch.where(index < limits, index, torch.full_like(index, -1)).to(torch.int32)


def _prefix_layout_1(selected, positions, block_table):
    return _prefix_layout(selected, positions, block_table, 1)


def _prefix_layout_2(selected, positions, block_table):
    return _prefix_layout(selected, positions, block_table, 2)


def _prefix_layout(selected, positions, block_table, ratio):
    """Short-search layout: a 128-entry window, the selected rows, and the paged row ids.

    Shapes from the host glue, which enforces them: ``selected`` is I32 ``[512, tokens]`` with
    ``tokens <= 6``, ``positions`` I32 ``[tokens]``, ``block_table`` I32 with at least 8 entries,
    and the three outputs are ``row_ids`` I32 ``[768, 1]``, ``attention_indices`` I32
    ``[640, tokens]`` and ``lengths`` I32 ``[tokens]``.  The caller discards the first
    (``_, indices, lengths = layout(...)``), which is why its role looked unclear.

    Three details are contract rather than incidental, and each is a way to get silently wrong
    indices:

    - the short window is bounded ``& 255`` - **not** by ``page_width`` and **not** the ``+ 512``
      that ``c1_indices`` uses;
    - ``row_ids`` carries ``+ 256``, again not ``+ 512``;
    - ``row_ids`` is written **only on the last token**, so it is a single flat vector rather than
      one per request.  Its first 256 entries are the identity.

    ``page_width = 128 / ratio`` is the only difference between the r1 and r2 registrations.
    """
    tokens = selected.shape[1]
    if selected.shape[0] != 512:
        raise ValueError(f"prefix_layout expects selected [512, tokens], got {tuple(selected.shape)}")
    if ratio not in (1, 2):
        raise ValueError(f"prefix_layout expects ratio 1 or 2, got {ratio}")
    page_width = 128 // ratio
    device = selected.device
    lane = torch.arange(64, device=device, dtype=torch.int32)
    minus_one = lambda like: torch.full_like(like, -1)

    indices = torch.empty((640, tokens), dtype=torch.int32, device=device)
    lengths = torch.empty((tokens,), dtype=torch.int32, device=device)
    for token in range(tokens):
        position = int(positions[token])
        for chunk in (0, 1):
            absolute = lane + chunk * 64 + position - 127
            indices[chunk * 64 : (chunk + 1) * 64, token] = torch.where(
                absolute >= 0, absolute & 255, minus_one(absolute)
            )
        count = 0
        for chunk in range(8):
            part = selected[chunk * 64 : (chunk + 1) * 64, token]
            indices[128 + chunk * 64 : 128 + (chunk + 1) * 64, token] = torch.where(
                part >= 0, part + 256, minus_one(part)
            )
            count += int((part >= 0).sum())
        lengths[token] = count + 128

    row_ids = torch.zeros((768, 1), dtype=torch.int32, device=device)
    row_ids[:256, 0] = torch.arange(256, device=device, dtype=torch.int32)
    last = tokens - 1
    for chunk in range(8):
        part = selected[chunk * 64 : (chunk + 1) * 64, last]
        safe = part.clamp(min=0)
        pages = safe // page_width
        blocks = block_table[pages.long()].to(torch.int32)
        physical = blocks * page_width + (safe % page_width) + 256
        row_ids[256 + chunk * 64 : 256 + (chunk + 1) * 64, 0] = torch.where(
            part >= 0, physical, minus_one(part)
        )
    return row_ids, indices, lengths


def _index_scores(query, weights, cache, pages, position, candidates, ratio, reindex, capacity):
    """Per-row index scores and their eight-row block maxima.

    Shapes from the host glue: ``query`` is BF16 ``[128, 32, batch]`` (head dim first, 32 heads),
    ``scores`` is F32 ``[width, batch]`` and ``block_scores`` F32 ``[(width/8 + 63)//64*64,
    batch]``.

    Per request, with ``visible = (position + 1) / ratio`` and ``visible_blocks = (visible + 7) / 8``:

    - ``blocks = reindex ? min(visible_blocks, 2048) : visible_blocks`` — **reindex caps at 2048,
      the plain path does not**;
    - ``logical_block = reindex ? candidates[block] : block`` — **`candidates` is not read at all
      when ``reindex`` is false**;
    - each of the eight rows is scored by ``key @ q`` over the head dim, ReLU'd at a **BF16
      boundary**, weighted per head, reduced, and masked to ``-inf`` past ``visible``;
    - ``block_scores[block]`` is the eight-row maximum, and on the plain path the **last visible
      block's maximum is forced to ``+inf``** so a partly-visible block still outranks the ones
      after it.

    That last sentinel is the detail most likely to be omitted: without it every request whose
    visible length is not a multiple of eight mis-selects at the boundary.
    """
    batch = position.numel()
    width = 16384 if reindex else int(capacity)
    if width <= 0 or width % 64:
        raise ValueError(f"index_scores needs a positive width divisible by 64, got {width}")
    device = query.device
    scores = torch.zeros((width, batch), dtype=torch.float32, device=device)
    block_rows = (width // 8 + 63) // 64 * 64
    block_scores = torch.zeros((block_rows, batch), dtype=torch.float32, device=device)

    for req in range(batch):
        visible = (int(position[req]) + 1) // ratio
        visible_blocks = (visible + 7) // 8
        blocks = min(visible_blocks, 2048) if reindex else visible_blocks
        q = query[..., req].float()                       # [128, heads]
        head_weights = weights[req].float() if weights.dim() > 1 else weights.float()
        for block in range(blocks):
            logical = int(candidates[block, req]) if reindex else block
            rows = torch.arange(8, device=device) + logical * 8
            keys = _index_keys(cache, pages, rows.reshape(1, -1), ratio).reshape(8, -1)
            raw = keys.float() @ q                        # [8, heads]
            rectified = torch.relu(raw.to(torch.bfloat16).float())
            row_scores = (rectified * head_weights.unsqueeze(0)).sum(-1).to(torch.bfloat16).float()
            row_scores = row_scores.masked_fill(rows >= visible, -torch.inf)
            scores[block * 8 : block * 8 + 8, req] = row_scores
            block_max = row_scores.max()
            if not reindex and block == (visible - 1) // 8:
                block_max = torch.tensor(float("inf"), device=device)
            block_scores[block, req] = block_max
    return scores, block_scores


def _v4_sparse_attn_bf16(q, kv, indices, attn_sink, softmax_scale):
    """Sparse MLA over a full ``kv`` workspace, selecting rows by ``indices``.

    Note the name: **``v4``, not ``v41``.**  This is the one op the tree's own model path
    (``dsv4/ops.py`` via ``dsv4_backend.py``) needs that the ``custom_deepseek_v41_*`` family does
    not provide, and it was outside the denominator this port was measured against.

    The kernel header gives the whole contract:

        main(q, kv, indices, attn_sink, softmax_scale, output, max_logits, softmax_lse)
        const int sequence_length = get_dim_size(kv, 1);
        const int topk_width = get_dim_size(indices, 0);

    So there is no separate SWA/Main split and no ``lengths`` argument: the row list is ``kv``
    itself, ``indices`` select into it, and the visible width is the full ``topk_width``.  Three
    outputs, of which the caller takes the first.

    That makes it ``_packed_attention`` with ``kv`` as the short-window half and an empty long
    half, and full lengths - the same arrangement already used for ``selected_mla_mme``.
    """
    # indices is [batch, topk]: the visible width is the TOPK axis, dim 1.  Using dim 0 made the
    # width the batch size, so the row list was truncated to the wrong length and the op disagreed
    # with packed_attention by 1.22 on a fixture where batch and topk were 2 and 4.
    width = indices.shape[1]
    lengths = torch.full((q.shape[0],), width, dtype=torch.int32, device=q.device)
    empty = kv[:0]
    output = _packed_attention(q, kv, empty, indices, attn_sink, softmax_scale, lengths)
    tokens, heads, _ = q.shape
    logits = torch.einsum("thd,kd->thk", q.float(), kv.float()) * softmax_scale.float()
    max_logits = logits.max(-1).values.to(torch.float32)
    softmax_lse = torch.logsumexp(logits, dim=-1).to(torch.float32)
    return output, max_logits, softmax_lse


def _sinkhorn4(value):
    """Twenty Sinkhorn alternations on each 4×4 block, epsilon 1e-6.

    The constants are baked into the kernel - ``for (int iteration = 0; iteration < 20; ...)``
    and ``+ 1.0e-6f`` - which is why the op takes no epsilon or count, and why 1Cat's Python only
    selects it when ``iterations == 20 and hc_eps == 1e-6``.

    The structure is not a symmetric loop, and the asymmetry is what the call site states:
    a **column** normalisation once, then nineteen iterations of **row then column**.  Starting
    the loop from the top would normalise one axis an extra time, which shifts every entry in the
    last bits while leaving the shape and the unit row sums intact.

    ``_mhc_gates_f32`` already contains this same recurrence inline; this is the standalone form
    the tree's own path calls, and sharing the code would be preferable except that the gates
    version is fused into a larger computation.
    """
    comb = value.float()
    if comb.shape[-2:] != (4, 4):
        raise ValueError(f"sinkhorn4 expects trailing (4, 4), got {tuple(comb.shape[-2:])}")
    eps = 1e-6
    comb = comb / (comb.sum(-2, keepdim=True) + eps)
    for _ in range(19):
        comb = comb / (comb.sum(-1, keepdim=True) + eps)
        comb = comb / (comb.sum(-2, keepdim=True) + eps)
    return comb


# Schema tables last, after every function they name: a table at module level executes at import,
# so any function it references must already be bound.  Two rounds of NameError came from
# functions appended below their own table entries.
_VLLM_GAUDI_SCHEMAS = (
    "tp2_exchange_peer(Tensor partial) -> Tensor",
    "tp2_exchange_peer_scheduled(Tensor partial, Tensor[] ready_outputs) -> Tensor",
    "pp_exchange_peer(Tensor partial, Tensor(a!) peer) -> Tensor(a!)",
    "pp_exchange_peer_graph(Tensor partial) -> Tensor",
    "tp2_allreduce_plain(Tensor partial) -> Tensor",
    "tp2_allreduce_residual_rms_norm_out(Tensor partial, Tensor residual, Tensor weight, "
    "Tensor(a!) reduced, Tensor(b!) normalized, Tensor(c!) residual_out, "
    "Tensor(d!) inverse_rms, float epsilon) -> ()",
)

_EXTRA_SCHEMAS = (
    ("custom_deepseek_v41_q_norm_projection_rope_gaudi2",
     "Tensor value, Tensor q_norm_weight, Tensor wq_b_weight, Tensor wq_b_channel_scale, Tensor positions, Tensor phase, float epsilon",
     _q_norm_projection_rope),
    ("custom_deepseek_v41_prefill_q_projection_rope_gaudi2",
     "Tensor value, Tensor weight, Tensor channel_scale, Tensor positions, Tensor table",
     _prefill_q_projection_rope),
    ("custom_deepseek_v41_ffn_norm_quant_gaudi2",
     "Tensor value, Tensor weight, float epsilon",
     _ffn_norm_quant),
    ("custom_deepseek_v41_reused_n256_fp8_gaudi2",
     "Tensor x, Tensor sx, Tensor ids, Tensor route, Tensor q13, Tensor q2, Tensor s13, Tensor s2, Tensor lookup, Tensor channel13, Tensor channel2",
     _reused_n256_fp8),
    ("custom_deepseek_v41_mla_mme_gaudi2",
     "Tensor q, Tensor swa, Tensor main, Tensor indices, Tensor sink, Tensor scale, Tensor lengths, Tensor swa_completion, Tensor main_completion, int swa_offset, int main_rows, int prefix_rows",
     _mla_mme_full),
    *_mla_rows_schemas(),
    ("custom_deepseek_v41_mla_bf16_pv_gaudi2",
     "Tensor q, Tensor swa, Tensor main, Tensor indices, Tensor sink, Tensor scale, Tensor lengths, Tensor swa_completion, Tensor main_completion, int swa_offset, int main_rows, int prefix_rows",
     _mla_mme_full),
    ("custom_deepseek_v41_decoded_attn_bf16_gaudi2",
     "Tensor q, Tensor swa, Tensor main, Tensor indices, Tensor sink, Tensor scale, Tensor lengths, Tensor swa_completion, Tensor main_completion, int offset, int main_rows",
     _decoded_attn_bf16),
    ("custom_deepseek_v41_expert_n256_fp8_gaudi2",
     "Tensor ids, Tensor q16, Tensor s16, Tensor lookup, bool normal=True",
     _expert_n256_fp8),
    ("custom_deepseek_v41_control_gemv_rrms_bf16_gaudi2",
     "Tensor input, Tensor weight, float epsilon",
     _control_gemv_rrms),
    ("custom_deepseek_v41_c1_indices_i32_gaudi2",
     "Tensor position, Tensor compressed, int ratio",
     _c1_indices),
    ("custom_deepseek_v41_prefill_permuted_bf16_gaudi2",
     "Tensor ids, Tensor q16, Tensor s16, Tensor lookup",
     _prefill_permuted_bf16),
    ("custom_deepseek_v41_mla_selected_woa_wob_fp8_roundtrip_gaudi2",
     "Tensor q, Tensor swa, Tensor main, Tensor selected, Tensor sink, Tensor scale, Tensor swa_completion, Tensor main_completion, int swa_offset, int main_rows, Tensor woa_weight, Tensor woa_channel_scale, Tensor positions, Tensor inverse_phase, Tensor wob_weight, Tensor wob_channel_scale",
     _mla_selected_woa_wob),
    ("custom_deepseek_v41_decoded_attn_block_bf16_gaudi2",
     "Tensor q, Tensor swa, Tensor main, Tensor indices, Tensor sink, Tensor scale, Tensor lengths, Tensor swa_completion, Tensor main_completion, int offset, int main_rows",
     _decoded_attn_block),
    ("custom_deepseek_v41_index_threshold_gaudi2",
     "Tensor scores, Tensor position, int ratio, int reindex, int blocks",
     _index_threshold),
    ("custom_deepseek_v41_index_emit_gaudi2",
     "Tensor scores, Tensor position, Tensor candidates, Tensor metadata, int ratio, int reindex, int blocks",
     _index_emit),
    ("custom_deepseek_v41_prefix_layout_r1_i32_gaudi2",
     "Tensor selected, Tensor positions, Tensor block_table",
     _prefix_layout_1),
    ("custom_deepseek_v41_prefix_layout_r2_i32_gaudi2",
     "Tensor selected, Tensor positions, Tensor block_table",
     _prefix_layout_2),
    ("custom_deepseek_v41_index_scores_gaudi2",
     "Tensor query, Tensor weights, Tensor cache, Tensor pages, Tensor position, Tensor candidates, int ratio, int reindex, int capacity",
     _index_scores),
    ("custom_deepseek_v4_sparse_attn_bf16_gaudi2",
     "Tensor q, Tensor kv, Tensor indices, Tensor attn_sink, Tensor softmax_scale",
     _v4_sparse_attn_bf16),
    ("custom_deepseek_v4_sinkhorn4_gaudi2",
     "Tensor input",
     _sinkhorn4),
    ("custom_deepseek_v41_route_pack_gaudi2",
     "Tensor x, Tensor sx, Tensor ids, Tensor route, Tensor inverse",
     _route_pack),
    ("custom_deepseek_v41_paged_mla_mme_gaudi2",
     "Tensor query, Tensor swa, Tensor main, Tensor row_ids, Tensor indices, Tensor sink, Tensor scale, Tensor lengths",
     _paged_mla_mme),
    ("custom_deepseek_v41_selected_mla_mme_gaudi2",
     "Tensor query, Tensor cache, Tensor indices, Tensor sink, Tensor scale, Tensor lengths",
     _selected_mla_mme),
    ("custom_deepseek_v41_rope_bf16_gaudi2", "Tensor value, Tensor positions, Tensor phase", _rope_forward),
    ("custom_deepseek_v41_rope_inverse_bf16_gaudi2", "Tensor value, Tensor positions, Tensor phase", _rope_inverse),
    ("custom_deepseek_v41_prefill_route_write_gaudi2", "Tensor(a!) cache, Tensor value, Tensor rows", _prefill_route_write),
    ("custom_deepseek_v41_attention_norm_bf16_gaudi2", "Tensor value, Tensor weight, float epsilon", _attention_norm),
    ("custom_deepseek_v41_bf16_linear_f32_gaudi2", "Tensor input, Tensor weight", _bf16_linear_f32),
)

_CACHE_SCHEMAS = (
    ("custom_deepseek_v41_compressor_pair_bf16_gaudi2",
     "Tensor(a!) kv_history, Tensor(b!) score_history, Tensor kv, Tensor score, Tensor position",
     _compressor_pair_bf16),
    ("custom_deepseek_v41_index_keys_gaudi2",
     "Tensor cache, Tensor pages, Tensor rows, int ratio",
     _index_keys),
    ("custom_deepseek_v41_index_keys_tiled_gaudi2",
     "Tensor cache, Tensor pages, Tensor rows, int ratio",
     _index_keys),
    ("custom_deepseek_v41_dense_fp8_gaudi2",
     "Tensor input, Tensor weight, Tensor channel_scale",
     _dense_fp8),
    ("custom_deepseek_v41_woa_fp8_roundtrip_wide_gaudi2",
     "Tensor input, Tensor weight, Tensor channel_scale",
     _woa_fp8_roundtrip_wide),
    # The narrow form shares this body: the pair differs in the pipeline width the
    # kernel is scheduled for, not in the arithmetic.
    ("custom_deepseek_v41_woa_fp8_roundtrip_gaudi2",
     "Tensor input, Tensor weight, Tensor channel_scale",
     _woa_fp8_roundtrip_wide),
    ("custom_deepseek_v41_router_top6_gaudi2",
     "Tensor scores, Tensor bias, Tensor bias_vl, Tensor image_mask",
     _router_top6),
    ("custom_deepseek_v41_router_logits_top6_gaudi2",
     "Tensor gate_logits, Tensor bias, Tensor bias_vl, Tensor image_mask",
     _router_logits_top6),
)
