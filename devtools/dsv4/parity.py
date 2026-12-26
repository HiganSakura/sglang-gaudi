"""Phase 0 parity harness for the Gaudi DeepSeek-V4.1 routed-expert MoE.

The plan's Phase 0 gate is "prepared vs generic <= ~2 bf16 ulp on every layer,
both shapes, plus top-1 logits agreement on 3 prompts".  ``moe.py`` binds one of
two operators per rank: the generic fused op, whose operand block is four tuples
of per-expert views (:meth:`moe.HpuMxfp4MoeWeights.expert_views`), and the
prepared vendor op, whose operand block is the stacked 16-bit stream
``moe.HpuPreparedMxfp4ExpertWeights`` builds.  This module is the out-of-model
half of that gate: it compares two MoE outputs, locates one decoder layer's
routed-expert tensors in a DeepSeek-V4.1 checkpoint, and implements the
independent CPU dequantization reference.  ``__main__`` runs the three-way
comparison (CPU reference, generic op, prepared op) for one layer at T=1 and
T=193 and prints a verdict.  The other half of the gate, top-1 logits
agreement across prompts, is the served-text sweep in
``dsv4/coherence_sweep.py``; this probe owns the per-layer ULP half.

Why an out-of-model probe: at TP8 with ``SGLANG_HPU_DSV4_RELEASE_EXPERT_SOURCE=0``
the prepared layout and the checkpoint source cannot both be resident -- the
source is dropped layer by layer, so a serve cannot A/B the two ops inside one
process.  This probe keeps one layer's source on the host, dumps it back to the
device, and runs both operators against it.  It never touches the model.

Import safety: this module imports ``torch`` and ``safetensors`` only.  It must
not import ``sglang.srt.hardware_backend.hpu.moe`` (or ``native``) at module
import, because ``moe`` pulls in ``native``, which loads the Gaudi extension on
first use and is unavailable on a plain CPU host; the operators are imported
lazily, inside the functions that run on the device.

The MXFP4 dequantization rule
-----------------------------

The rule implemented by :func:`dequant_mxfp4` is:

* the checkpoint stores the routed experts as packed MXFP4, two E2M1 (4-bit)
  codes per ``uint8`` byte, **low nibble first**: the low nibble is the even
  element of the reduction axis and the high nibble the odd one.  This is
  stated verbatim in the ``moe.py`` module docstring ("two E2M1 codes per
  ``int8`` byte, low nibble first"), and it is the same packed byte stream
  :func:`moe._prepare_q16_tensor` rearranges for the hardware unpacker;
* every ``block_size`` (32) consecutive elements of the reduction axis share
  one E8M0 scale byte, exactly the group the prepared stream stores one scale
  per (`moe._prepare_s16_tensor` places each E8M0 byte into a BF16 exponent, one
  per 32 values);
* the E8M0 byte encodes a power-of-two scale ``2 ** (byte - 127)``.  ``moe.py``
  never expands the scale arithmetically -- ``moe._prepare_s16_tensor`` shifts
  the byte into a BF16 exponent field (``(byte << 7).view(bfloat16)``), which is
  the same value on ``byte in [1, 254]`` and is the reason this reference
  decodes the byte the same way; and
* the E2M1 magnitude table is ``(0, 0.5, 1, 1.5, 2, 3, 4, 6)`` with the sign in
  bit 3, the layout used by SGLang's own MXFP4 utility
  (``sglang/srt/layers/quantization/mxfp4_tensor.py``, ``MXFP4QuantizeUtil``).

The one place this reference and the prepared stream can differ is the extreme
E8M0 codes.  ``moe._prepare_s16_tensor`` encodes ``byte`` as the BF16 exponent
field, so the stream reads code 0 as ``0.0`` and 255 as ``inf``, while
``2 ** (byte - 127)`` gives ``2 ** -127`` and ``2 ** 128``.  ``moe._normal_scales``
flags a layer whose byte range leaves ``[2, 254]`` for exactly that reason, and
the served path keeps the extremes off the experts; this reference keeps the
mathematical decode.  A large byte paired with a large E2M1 magnitude can also
overflow a bf16 product, which the stream's bf16 exponent does as well.

The swiglu clamp
----------------

DeepSeek-V4.1 clamps the gated activation: ``gate`` is clamped to ``at most
swiglu_limit``, ``up`` to ``[-swiglu_limit, swiglu_limit]``, and the product is
taken as ``silu(gate) * up`` evaluated in fp32
(``sglang/kernels/ops/moe/dsv4.py``, ``silu_and_mul_clamp_hpu``, and
``sglang/srt/layers/moe/moe_runner/triton_utils/fused_moe.py`` /
``deep_gemm.py:_apply_swiglu_limit``, which assert ``swiglu_limit == 10`` for
V4).  The two Gaudi kernels in ``moe.py`` expose no clamp input, so the
operators this probe compares do **not** apply it (``moe.py`` module docstring:
"the kernel exposes no clamp input, so ``swiglu_limit`` is not applied on this
path").  :func:`reference_moe` applies the clamp by default -- it is the
checkpoint's semantics -- and ``--no-clamp`` reproduces what the operators
compute.

The checkpoint tensor names
---------------------------

The checkpoint locator matches the two spellings the loader accepts for a
routed expert (``models/deepseek_v4.py``, ``remap_weight_name_to_dpsk_hf_format``
maps ``.w1.``/``.w2.``/``.w3.`` to ``gate_proj``/``down_proj``/``up_proj`` and
`.scale` to ``weight_scale_inv``; ``fused_moe_triton/layer.py``,
``make_expert_params_mapping`` consumes the latter).  It accepts ``w1|gate_proj``,
``w2|down_proj`` and ``w3|up_proj`` under both ``mlp`` and ``ffn``, with an
optional ``model.`` prefix, and scales under ``weight_scale_inv``, ``weight_scale``,
``scale_inv`` or ``scale``.  It infers the expert count from the keys present
(``0..max``) unless ``expert_ids`` is passed.  The exact on-disk spelling could
not be verified without the checkpoint; see ``load_routed_experts``.
"""

from __future__ import annotations

import argparse
import contextlib
import dataclasses
import glob
import json
import os
from typing import Optional, Sequence

import torch
import torch.nn.functional as F
from safetensors import safe_open

# The checkpoint block size of the MXFP4 routed experts, mirrored from
# ``moe.MXFP4_BLOCK_SIZE``; duplicated so this module never imports ``moe`` at
# import time.
MXFP4_BLOCK_SIZE = 32

# The E2M1 magnitudes, indexed by the low three bits of a 4-bit code; the sign
# is bit 3 (``sglang/srt/layers/quantization/mxfp4_tensor.py``).  The values are
# exactly representable in BF16, so the dequantized weights are exact.
_E2M1_MAGNITUDES = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)

# The V4 swiglu clamp is 10 in every kernel that implements it; the checkpoint
# config may not carry the field, so this is the fallback when it does not.
DEFAULT_SWIGLU_LIMIT = 10.0


# ---------------------------------------------------------------------------
# (a) bf16 ULP comparison
# ---------------------------------------------------------------------------


@dataclasses.dataclass(frozen=True)
class ULPReport:
    """The bf16-unit-in-the-last-place distance from a reference to a candidate.

    ``max_ulp`` and ``mean_ulp`` count representable bf16 values between the two
    operands: one ULP is one step along the bf16 lattice, so identical tensors
    report ``0`` and a one-bit mantissa change reports ``1``.  The distance is
    measured per element and then reduced, which keeps an isolated flip from
    being hidden by the mean.

    ``nan_mismatches`` counts elements where exactly one side is NaN; those set
    ``max_ulp`` to ``inf`` because a NaN has no finite distance to a number, and
    they fail the report even when every other element agrees.
    """

    max_ulp: float
    mean_ulp: float
    numel: int
    tolerance: float
    nan_mismatches: int

    @property
    def passed(self) -> bool:
        return self.nan_mismatches == 0 and self.max_ulp <= self.tolerance

    def describe(self) -> str:
        return (
            f"max={self.max_ulp:.4g} ulp mean={self.mean_ulp:.4g} ulp "
            f"(n={self.numel}, tol={self.tolerance:g}, "
            f"nan={self.nan_mismatches})"
        )


def _bf16_monotonic_keys(value: torch.Tensor) -> torch.Tensor:
    """Map bf16 bit patterns to a monotonic int64 key.

    bf16 is sign-magnitude, so its raw bits are not ordered: ``-1.0`` (0xBF80)
    sorts above ``1.0`` (0x3F80) as an unsigned integer.  Folding the sign into
    the low 15 bits produces a key where every step is one representable value,
    including the ``-0``/``+0`` boundary, which is what makes the key difference
    a ULP count rather than a value difference.
    """
    bits = value.to(torch.bfloat16).contiguous().view(torch.int16).to(torch.int64)
    bits &= 0xFFFF
    magnitude = bits & 0x7FFF
    negative = (bits >> 15).bool()
    return torch.where(negative, 0x7FFF - magnitude, 0x8000 + magnitude)


def bf16_ulp_difference(
    reference: torch.Tensor,
    candidate: torch.Tensor,
    *,
    tolerance: float = 2.0,
) -> ULPReport:
    """Compare two MoE outputs in bf16 ULP and score them against ``tolerance``.

    Both operands are rounded to bf16 first (half of the gate *is* the bf16
    rounding of the operator output), then each element is located on the bf16
    lattice and the lattice step count is reduced.  A shape mismatch is a
    contract violation, not a distance, so it raises.
    """
    if reference.shape != candidate.shape:
        raise ValueError(
            f"MoE outputs must share a shape, got {tuple(reference.shape)} and "
            f"{tuple(candidate.shape)}"
        )
    ref = reference.to(torch.bfloat16).reshape(-1)
    cand = candidate.to(torch.bfloat16).reshape(-1)
    ref_nan = torch.isnan(ref)
    cand_nan = torch.isnan(cand)
    nan_mismatches = int((ref_nan ^ cand_nan).sum().item())

    steps = (_bf16_monotonic_keys(ref) - _bf16_monotonic_keys(cand)).abs()
    steps = steps.to(torch.float64)
    both_nan = ref_nan & cand_nan
    steps = torch.where(both_nan, torch.zeros_like(steps), steps)
    if nan_mismatches:
        one_nan = ref_nan ^ cand_nan
        steps = torch.where(one_nan, torch.full_like(steps, float("inf")), steps)

    if steps.numel() == 0:
        max_ulp = mean_ulp = 0.0
    else:
        max_ulp = float(steps.max().item())
        mean_ulp = float(steps.mean().item())
    return ULPReport(
        max_ulp=max_ulp,
        mean_ulp=mean_ulp,
        numel=int(steps.numel()),
        tolerance=float(tolerance),
        nan_mismatches=nan_mismatches,
    )


# ---------------------------------------------------------------------------
# (b) checkpoint locator
# ---------------------------------------------------------------------------

_ROLE_ALIASES = {
    "gate": ("w1", "gate_proj"),
    "up": ("w3", "up_proj"),
    "down": ("w2", "down_proj"),
}
_ROLE_BY_ALIAS = {
    alias: role for role, aliases in _ROLE_ALIASES.items() for alias in aliases
}
_SCALE_SUFFIXES = ("weight_scale_inv", "weight_scale", "scale_inv", "scale")


def classify_expert_key(key: str, layer_id: int) -> Optional[tuple[int, str, str]]:
    """Classify one safetensors key as ``(expert, role, kind)`` for a layer.

    Returns ``None`` for a key that is not this layer's routed experts.  The
    ``layers.<id>.`` search is anchored on the trailing dot so layer ``1`` does
    not match ``layers.10.``; ``role`` is one of ``gate``/``up``/``down`` and
    ``kind`` is ``weight`` or ``scale``.
    """
    prefix = f"layers.{layer_id}."
    index = key.find(prefix)
    if index == -1:
        return None
    if index > 0 and key[index - 1] != ".":
        return None
    parts = key[index + len(prefix) :].split(".")
    if len(parts) < 5 or parts[0] not in ("mlp", "ffn") or parts[1] != "experts":
        return None
    try:
        expert = int(parts[2])
    except ValueError:
        return None
    role = _ROLE_BY_ALIAS.get(parts[3])
    if role is None:
        return None
    suffix = ".".join(parts[4:])
    if suffix == "weight":
        kind = "weight"
    elif suffix in _SCALE_SUFFIXES:
        kind = "scale"
    else:
        return None
    return expert, role, kind


def e8m0_bytes(scale: torch.Tensor) -> torch.Tensor:
    """Return the E8M0 byte view of an expert scale tensor.

    Mirrors ``moe._e8m0_bytes``: a checkpoint ships the scales as
    ``float8_e8m0fnu`` or, on the float32 paths, as float32, and both encode the
    same power-of-two scale, so the byte is either the storage byte itself or
    the float32 exponent field.
    """
    if scale.dtype == torch.uint8:
        return scale
    if scale.dtype == torch.float8_e8m0fnu:
        return scale.contiguous().view(torch.uint8)
    if scale.dtype == torch.float32:
        return ((scale.contiguous().view(torch.int32) >> 23) & 0xFF).to(torch.uint8)
    raise TypeError(f"unsupported MXFP4 scale dtype {scale.dtype}")


@dataclasses.dataclass(frozen=True)
class RoutedExpertTensors:
    """One decoder layer's routed experts, stacked into the operator ABI.

    ``w13`` is the fused gate/up matrix in checkpoint ``[N, K]`` order with the
    gate rows first and the up rows second (``moe._pad_split_rows`` relies on
    exactly that split); ``w13_scale`` holds one E8M0 byte per 32 reduction
    elements.  ``w2`` is the down projection.  The scales are normalized to
    ``uint8`` so both the generic op's ``d_scale_*`` views and the prepared
    stream's ``_prepare_s16`` receive the operator's dtype.
    """

    layer_id: int
    num_experts: int
    hidden_size: int
    intermediate_size: int
    w13: torch.Tensor
    w13_scale: torch.Tensor
    w2: torch.Tensor
    w2_scale: torch.Tensor


def _layer_weight_keys(checkpoint_dir: str, layer_id: int) -> dict[str, str]:
    """Map every routed-expert key of one layer to the shard holding it.

    With ``model.safetensors.index.json`` present this is a header read, so only
    the shards that actually own a key are opened later; without it each shard's
    safetensors header is read, which still avoids materializing any tensor.
    """
    index_path = os.path.join(checkpoint_dir, "model.safetensors.index.json")
    if os.path.isfile(index_path):
        with open(index_path) as handle:
            weight_map = json.load(handle).get("weight_map", {})
        return {
            key: os.path.join(checkpoint_dir, shard)
            for key, shard in weight_map.items()
            if classify_expert_key(key, layer_id) is not None
        }
    mapping: dict[str, str] = {}
    for shard in sorted(glob.glob(os.path.join(checkpoint_dir, "*.safetensors"))):
        with safe_open(shard, framework="pt") as handle:
            for key in handle.keys():
                if classify_expert_key(key, layer_id) is not None:
                    mapping[key] = shard
    return mapping


def load_routed_experts(
    checkpoint_dir: str,
    layer_id: int,
    *,
    expert_ids: Optional[Sequence[int]] = None,
) -> RoutedExpertTensors:
    """Load one layer's routed-expert tensors without loading the whole model.

    Only the keys that belong to ``layer_id`` are read, and only from the shards
    that carry them, so a 40-layer checkpoint costs one layer of I/O.  The
    on-disk spelling is matched by :func:`classify_expert_key`; the exact names
    in this checkpoint were not verified (the device is exclusive), so a
    locator miss raises with the key count it saw rather than silently returning
    an empty stack.
    """
    if not os.path.isdir(checkpoint_dir):
        raise FileNotFoundError(f"checkpoint directory not found: {checkpoint_dir}")
    keys = _layer_weight_keys(checkpoint_dir, layer_id)
    if not keys:
        raise ValueError(
            f"no routed-expert keys for layer {layer_id} under {checkpoint_dir}; "
            "the checkpoint spelling may differ from the w1/w2/w3 and "
            "gate_proj/down_proj/up_proj aliases this locator matches"
        )
    records: dict[tuple[int, str, str], tuple[str, str]] = {}
    for key, shard in keys.items():
        classified = classify_expert_key(key, layer_id)
        if classified is None:  # unreachable: _layer_weight_keys already filtered
            continue
        records[classified] = (shard, key)

    present = sorted({expert for expert, _, _ in records})
    if expert_ids is None:
        expert_ids = list(range(present[-1] + 1))
    else:
        expert_ids = list(expert_ids)
    missing = [
        (expert, role, kind)
        for expert in expert_ids
        for role in ("gate", "up", "down")
        for kind in ("weight", "scale")
        if (expert, role, kind) not in records
    ]
    if missing:
        raise ValueError(
            f"layer {layer_id} is missing {len(missing)} routed-expert tensors, "
            f"first {missing[0]}; found {len(records)} keys"
        )

    with contextlib.ExitStack() as stack:
        handles: dict[str, object] = {}

        def read(shard: str, key: str) -> torch.Tensor:
            handle = handles.get(shard)
            if handle is None:
                handle = stack.enter_context(safe_open(shard, framework="pt"))
                handles[shard] = handle
            return handle.get_tensor(key)  # type: ignore[attr-defined]

        gates, ups, downs = [], [], []
        gate_scales, up_scales, down_scales = [], [], []
        for expert in expert_ids:
            gates.append(read(*records[(expert, "gate", "weight")]))
            ups.append(read(*records[(expert, "up", "weight")]))
            downs.append(read(*records[(expert, "down", "weight")]))
            gate_scales.append(e8m0_bytes(read(*records[(expert, "gate", "scale")])))
            up_scales.append(e8m0_bytes(read(*records[(expert, "up", "scale")])))
            down_scales.append(e8m0_bytes(read(*records[(expert, "down", "scale")])))

    gate = torch.stack(gates, dim=0)
    up = torch.stack(ups, dim=0)
    down = torch.stack(downs, dim=0)
    if gate.shape != up.shape:
        raise ValueError(
            f"layer {layer_id} gate {tuple(gate.shape)} and up "
            f"{tuple(up.shape)} must match"
        )
    # gate/up are [E, I, H/2] and down is [E, H, I/2]; the two must describe
    # one hidden width and one intermediate width or the layer is not the
    # checkpoint layout this harness assumes.
    if down.shape[0] != gate.shape[0]:
        raise ValueError(
            f"layer {layer_id} has {gate.shape[0]} gate/up experts but "
            f"{down.shape[0]} down experts"
        )
    if down.shape[1] != gate.shape[2] * 2 or down.shape[2] * 2 != gate.shape[1]:
        raise ValueError(
            f"layer {layer_id} expert tensors are not the [E, I, H/2] / "
            f"[E, H, I/2] layout: gate {tuple(gate.shape)}, "
            f"down {tuple(down.shape)}"
        )
    intermediate = gate.shape[1]
    hidden = gate.shape[2] * 2
    return RoutedExpertTensors(
        layer_id=layer_id,
        num_experts=len(expert_ids),
        hidden_size=hidden,
        intermediate_size=intermediate,
        w13=torch.cat((gate, up), dim=1).contiguous(),
        w13_scale=torch.cat(
            (torch.stack(gate_scales), torch.stack(up_scales)), dim=1
        ).contiguous(),
        w2=down.contiguous(),
        w2_scale=torch.stack(down_scales).contiguous(),
    )


# ---------------------------------------------------------------------------
# (c) CPU dequantization reference
# ---------------------------------------------------------------------------


def dequant_mxfp4(
    packed: torch.Tensor,
    scale: torch.Tensor,
    *,
    dtype: torch.dtype = torch.bfloat16,
    block_size: int = MXFP4_BLOCK_SIZE,
) -> torch.Tensor:
    """Dequantize packed MXFP4 ``[..., K/2]`` with E8M0 scales ``[..., K/block]``.

    See the module docstring for the rule and its provenance.  ``block_size`` is
    a parameter so the block geometry can be exercised on a tiny hand-computed
    case; the served path is 32.
    """
    if packed.dtype != torch.uint8:
        raise TypeError(f"packed MXFP4 must be uint8, got {packed.dtype}")
    if packed.ndim == 0 or scale.ndim == 0:
        raise ValueError("packed MXFP4 and its scales must be at least 1-D")
    if packed.shape[:-1] != scale.shape[:-1]:
        raise ValueError(
            f"packed {tuple(packed.shape)} and scale {tuple(scale.shape)} must "
            "share every dimension but the last"
        )
    if packed.shape[-1] * 2 != scale.shape[-1] * block_size:
        raise ValueError(
            f"packed width {packed.shape[-1]} and scale width {scale.shape[-1]} "
            f"do not describe one reduction axis at block size {block_size}"
        )
    low = packed & 0x0F
    high = (packed >> 4) & 0x0F
    codes = torch.stack((low, high), dim=-1).reshape(
        *packed.shape[:-1], packed.shape[-1] * 2
    )
    magnitudes = torch.tensor(
        _E2M1_MAGNITUDES, dtype=torch.float32, device=packed.device
    )
    sign = 1.0 - 2.0 * (codes >> 3).to(torch.float32)
    magnitude = magnitudes[(codes & 0x07).to(torch.int64)]
    exponents = e8m0_bytes(scale).to(torch.float32)
    factors = torch.exp2(exponents - 127.0).repeat_interleave(block_size, dim=-1)
    return (sign * magnitude * factors).to(dtype)


def reference_moe(
    hidden_states: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    w13: torch.Tensor,
    w13_scale: torch.Tensor,
    w2: torch.Tensor,
    w2_scale: torch.Tensor,
    *,
    swiglu_limit: Optional[float] = None,
    block_size: int = MXFP4_BLOCK_SIZE,
    dtype: torch.dtype = torch.bfloat16,
    expert_ids: Optional[Sequence[int]] = None,
) -> torch.Tensor:
    """Run one layer's routed experts in plain torch as the numeric reference.

    The compute is the operators' in fp32: the weights are dequantized to
    ``dtype`` (bf16 by default, where the MXFP4 values are exact) and upcast, the
    gate/up and down projections are fp32 matmuls, and the swiglu product is
    rounded back to ``dtype`` only at the end.  Experts are processed one at a
    time and only those any token routes to, which keeps the peak footprint to a
    single expert's matrices instead of the whole layer's.

    ``topk_ids`` may carry the EP ``-1`` drop sentinel (``moe.localize`` rewrites
    it before either operator sees it); those slots are skipped here, so the
    reference computes the same partial sum a single rank would.
    """
    if hidden_states.shape[-1] != w13.shape[-1] * 2:
        raise ValueError(
            f"hidden width {hidden_states.shape[-1]} is not twice the packed "
            f"gate/up width {w13.shape[-1]}"
        )
    if topk_ids.shape != topk_weights.shape:
        raise ValueError(
            f"routing ids {tuple(topk_ids.shape)} and weights "
            f"{tuple(topk_weights.shape)} must share a shape"
        )
    intermediate = w13.shape[1] // 2
    if w2.shape[0] != w13.shape[0]:
        raise ValueError(
            f"gate/up has {w13.shape[0]} experts but down has {w2.shape[0]}"
        )
    if w2.shape[1] != hidden_states.shape[-1] or w2.shape[2] * 2 != intermediate:
        raise ValueError(
            f"down projection must be [E, {hidden_states.shape[-1]}, "
            f"{intermediate // 2}] but is {tuple(w2.shape)}"
        )

    activations = hidden_states.to(torch.float32)
    routing_ids = topk_ids.to(torch.int64)
    routing_weights = topk_weights.to(torch.float32)
    output = torch.zeros_like(activations)

    if expert_ids is None:
        used = torch.unique(routing_ids[routing_ids >= 0])
        expert_ids = [int(expert) for expert in used.tolist()]
    for expert in expert_ids:
        hits = routing_ids == expert
        if not bool(hits.any()):
            continue
        tokens = hits.any(dim=1)
        weight = (routing_weights * hits.to(torch.float32)).sum(dim=1)[tokens]
        x = activations[tokens]
        gate_up = dequant_mxfp4(
            w13[expert], w13_scale[expert], dtype=dtype, block_size=block_size
        ).to(torch.float32) @ x.transpose(0, 1)
        gate = gate_up[:intermediate].transpose(0, 1)
        up = gate_up[intermediate:].transpose(0, 1)
        if swiglu_limit is not None:
            gate = gate.clamp(max=swiglu_limit)
            up = up.clamp(min=-swiglu_limit, max=swiglu_limit)
        activated = F.silu(gate) * up
        down = dequant_mxfp4(
            w2[expert], w2_scale[expert], dtype=dtype, block_size=block_size
        ).to(torch.float32)
        output[tokens] += weight.unsqueeze(1) * (activated @ down.transpose(0, 1))
    return output.to(dtype)


# ---------------------------------------------------------------------------
# The device probe
# ---------------------------------------------------------------------------


def _resolve_swiglu_limit(checkpoint_dir: str, override: Optional[float]) -> float:
    """Resolve the layer's swiglu clamp from the checkpoint config or the flag.

    V4.1's kernels assert the limit is 10 (``deep_gemm._apply_swiglu_limit``,
    ``fused_moe``), but the config schema this tree reads does not declare the
    field, so a checkpoint without it falls back to :data:`DEFAULT_SWIGLU_LIMIT`.
    """
    if override is not None:
        return override
    config_path = os.path.join(checkpoint_dir, "config.json")
    if os.path.isfile(config_path):
        with open(config_path) as handle:
            payload = json.load(handle)
        for source in (payload, payload.get("text_config") or {}):
            if isinstance(source, dict) and source.get("swiglu_limit") is not None:
                return float(source["swiglu_limit"])
    return DEFAULT_SWIGLU_LIMIT


def _resolve_top_k(checkpoint_dir: str) -> int:
    config_path = os.path.join(checkpoint_dir, "config.json")
    if os.path.isfile(config_path):
        with open(config_path) as handle:
            payload = json.load(handle)
        for source in (payload, payload.get("text_config") or {}):
            if isinstance(source, dict) and source.get("num_experts_per_tok"):
                return int(source["num_experts_per_tok"])
    return 6


def _synthetic_inputs(
    tokens: int,
    hidden_size: int,
    num_experts: int,
    top_k: int,
    *,
    seed: int,
    dtype: torch.dtype,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Deterministic random inputs for a shape, absent a dump with real ones.

    The routed ids come from a per-token top-k over random logits, so they are
    distinct like a router's, and the weights are their softmax -- the shape of
    a real routing, not a real one.  The plan's gate wants real routed ids; pass
    ``--inputs`` with a dump from a serve for those.
    """
    generator = torch.Generator(device="cpu").manual_seed(seed)
    hidden = torch.randn((tokens, hidden_size), generator=generator).to(dtype)
    logits = torch.rand((tokens, num_experts), generator=generator)
    ids = logits.topk(top_k, dim=-1).indices.to(torch.int64)
    picked = logits.gather(-1, ids)
    weights = torch.softmax(picked, dim=-1).to(dtype)
    return hidden, ids, weights


def _load_dump(path: str) -> dict[int, tuple[torch.Tensor, torch.Tensor, torch.Tensor]]:
    """Load dumped ``(hidden_states, topk_ids, topk_weights)`` keyed by tokens.

    A dump is either a single triple (used for every requested shape, whose
    token count must match) or a mapping of token count to that triple.
    """
    payload = torch.load(path, map_location="cpu")
    if not isinstance(payload, dict):
        raise TypeError(f"an input dump must be a dict, got {type(payload).__name__}")
    if "hidden_states" in payload:
        hidden = payload["hidden_states"]
        return {
            int(hidden.shape[0]): (
                hidden,
                payload["topk_ids"],
                payload["topk_weights"],
            )
        }
    dumps: dict[int, tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = {}
    for tokens, triple in payload.items():
        dumps[int(tokens)] = (
            triple["hidden_states"],
            triple["topk_ids"],
            triple["topk_weights"],
        )
    return dumps


def _run_generic(
    moe,
    layer: torch.nn.Module,
    hidden: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
) -> torch.Tensor:
    """Run the generic fused operator on one layer's per-expert views.

    ``_PREPARED_MOE`` is forced off while the weights are bound so a device
    environment that sets ``SGLANG_HPU_DSV4_PREPARED_MOE`` still builds the
    per-expert views for this comparison instead of releasing them; the flag is
    restored before the operator runs.
    """
    saved = (moe._PREPARED_MOE, moe._RELEASE_SOURCE)
    moe._PREPARED_MOE = False
    try:
        weights = moe.HpuMxfp4MoeWeights(layer)
    finally:
        moe._PREPARED_MOE, moe._RELEASE_SOURCE = saved
    if weights.prepared is not None or weights.expert_operands is None:
        raise RuntimeError("the generic operator's per-expert views were not bound")
    return moe.mxfp4_moe(hidden, topk_weights, topk_ids, weights).to(torch.bfloat16)


def _run_prepared(
    moe,
    layer: torch.nn.Module,
    hidden: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
) -> torch.Tensor:
    """Run the prepared vendor operator on the same layer's stacked stream."""
    weights = moe.HpuPreparedMxfp4ExpertWeights(layer)
    return moe._prepared_mxfp4_moe(hidden, topk_weights, topk_ids, weights).to(
        torch.bfloat16
    )


def _parse_args(argv: Optional[Sequence[str]]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Compare the Gaudi DeepSeek-V4.1 generic and prepared MXFP4 routed "
            "experts against a CPU dequantization reference for one layer."
        )
    )
    parser.add_argument(
        "--checkpoint",
        default="/data/DeepSeek-V4.1-Flash",
        help="DeepSeek-V4.1 checkpoint directory (safetensors)",
    )
    parser.add_argument("--layer", type=int, required=True, help="decoder layer id")
    parser.add_argument(
        "--tokens",
        default="1,193",
        help="comma-separated token counts to compare (default: 1,193)",
    )
    parser.add_argument(
        "--inputs",
        default=None,
        help=(
            "optional torch.save dump of hidden_states/topk_ids/topk_weights, "
            "either a single triple or a mapping of token count to one"
        ),
    )
    parser.add_argument(
        "--swiglu-limit",
        type=float,
        default=None,
        help="swiglu clamp override (default: the checkpoint config, else 10)",
    )
    parser.add_argument(
        "--no-clamp",
        action="store_true",
        help="drop the clamp from the CPU reference (what the Gaudi ops compute)",
    )
    parser.add_argument(
        "--tolerance",
        type=float,
        default=2.0,
        help="ULP tolerance for prepared vs generic (the gate; default 2)",
    )
    parser.add_argument(
        "--reference-tolerance",
        type=float,
        default=16.0,
        help=(
            "ULP tolerance for the CPU reference legs; looser than the gate "
            "because the reference accumulates in fp32 and the kernels in bf16 "
            "(default 16)"
        ),
    )
    parser.add_argument("--device", default="hpu", help="operator device (default hpu)")
    parser.add_argument("--seed", type=int, default=0, help="synthetic input seed")
    parser.add_argument("--out", default=None, help="write the JSON report here")
    return parser.parse_args(argv)


def _token_counts(raw: str) -> list[int]:
    counts = [int(part) for part in raw.split(",") if part.strip()]
    if not counts or any(count <= 0 for count in counts):
        raise ValueError(f"--tokens must be positive integers, got {raw!r}")
    return counts


def main(argv: Optional[Sequence[str]] = None) -> int:
    """Run the three-way comparison and return a process exit status."""
    args = _parse_args(argv)
    tensors = load_routed_experts(args.checkpoint, args.layer)
    limit = (
        None
        if args.no_clamp
        else _resolve_swiglu_limit(args.checkpoint, args.swiglu_limit)
    )
    top_k = _resolve_top_k(args.checkpoint)
    dumps = _load_dump(args.inputs) if args.inputs else {}

    report: dict = {
        "layer": args.layer,
        "checkpoint": args.checkpoint,
        "num_experts": tensors.num_experts,
        "hidden_size": tensors.hidden_size,
        "intermediate_size": tensors.intermediate_size,
        "swiglu_limit": limit,
        "tolerance": args.tolerance,
        "reference_tolerance": args.reference_tolerance,
        "shapes": [],
    }
    print(
        f"layer {args.layer}: experts={tensors.num_experts} "
        f"hidden={tensors.hidden_size} intermediate={tensors.intermediate_size} "
        f"swiglu_limit={limit} top_k={top_k}"
    )

    # The operators are imported here, not at module import: this is the first
    # point that needs the native extension.
    moe = None
    device = torch.device(args.device)
    overall = True

    for tokens in _token_counts(args.tokens):
        if tokens in dumps:
            hidden, ids, weights = dumps[tokens]
        elif dumps:
            raise ValueError(
                f"--inputs has no dump for {tokens} tokens (has {sorted(dumps)})"
            )
        else:
            hidden, ids, weights = _synthetic_inputs(
                tokens,
                tensors.hidden_size,
                tensors.num_experts,
                top_k,
                seed=args.seed + tokens,
                dtype=torch.bfloat16,
            )
        # Validate dumped shapes against this layer before moving anything.
        if hidden.shape != (tokens, tensors.hidden_size):
            raise ValueError(
                f"dump for {tokens} tokens has hidden shape {tuple(hidden.shape)}, "
                f"expected {(tokens, tensors.hidden_size)}"
            )
        if ids.shape != (tokens, weights.shape[-1]):
            raise ValueError(
                f"dump for {tokens} tokens has ids {tuple(ids.shape)} and "
                f"weights {tuple(weights.shape)}"
            )

        reference = reference_moe(
            hidden,
            ids,
            weights,
            tensors.w13,
            tensors.w13_scale,
            tensors.w2,
            tensors.w2_scale,
            swiglu_limit=limit,
        )
        shape_report = {
            "tokens": tokens,
            "cases": [],
        }
        print(f"\nT={tokens}  (reference clamp={'on' if limit is not None else 'off'})")

        if moe is None:
            from sglang.srt.hardware_backend.hpu import moe as hpu_moe

            moe = hpu_moe
            layer = torch.nn.Module()
            layer.layer_id = args.layer
            layer.moe_ep_size = 1
            layer.w13_weight = tensors.w13.to(device)
            layer.w2_weight = tensors.w2.to(device)
            layer.w13_weight_scale_inv = tensors.w13_scale.to(device)
            layer.w2_weight_scale_inv = tensors.w2_scale.to(device)

        # Each operator is run on its own: a missing native extension for the
        # prepared op must not hide the generic op's result, and vice versa.
        outputs: dict[str, torch.Tensor] = {}
        for leg, runner in (("generic", _run_generic), ("prepared", _run_prepared)):
            try:
                outputs[leg] = runner(
                    moe,
                    layer,
                    hidden.to(device),
                    ids.to(device),
                    weights.to(device),
                ).cpu()
            except Exception as error:  # pragma: no cover - device only
                print(f"  {leg} operator unavailable: {type(error).__name__}: {error}")
                shape_report.setdefault("errors", {})[leg] = (
                    f"{type(error).__name__}: {error}"
                )

        if "generic" in outputs and "prepared" in outputs:
            result = bf16_ulp_difference(
                outputs["generic"], outputs["prepared"], tolerance=args.tolerance
            )
            overall = overall and result.passed
            verdict = "PASS" if result.passed else "FAIL"
            print(f"  prepared vs generic: {result.describe()} {verdict}")
            shape_report["cases"].append(
                {
                    "leg": "prepared_vs_generic",
                    "max_ulp": result.max_ulp,
                    "mean_ulp": result.mean_ulp,
                    "passed": result.passed,
                }
            )
        else:
            overall = False

        for candidate in sorted(outputs):
            result = bf16_ulp_difference(
                reference,
                outputs[candidate],
                tolerance=args.reference_tolerance,
            )
            # The reference leg is a dequant sanity check, not the gate: a
            # clamp-only mismatch is expected because the Gaudi kernels do not
            # clamp, so it is reported but does not by itself fail the run.
            note = ""
            if not result.passed and limit is not None:
                note = "  (clamp active; the kernels do not clamp -> try --no-clamp)"
            print(
                f"  {candidate} vs reference: {result.describe()} "
                f"{'PASS' if result.passed else 'CHECK'}{note}"
            )
            shape_report["cases"].append(
                {
                    "leg": f"{candidate}_vs_reference",
                    "max_ulp": result.max_ulp,
                    "mean_ulp": result.mean_ulp,
                    "passed": result.passed,
                }
            )
        report["shapes"].append(shape_report)

    if args.out:
        with open(args.out, "w") as handle:
            json.dump(report, handle, indent=2)
        print(f"\nwrote {args.out}")

    print(f"\nverdict: {'PASS' if overall else 'FAIL'}")
    return 0 if overall else 1


if __name__ == "__main__":
    raise SystemExit(main())
