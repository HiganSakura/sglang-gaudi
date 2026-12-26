"""Map every tensor in a prepared shard to the parameter that should receive it.

This is the assignment layer's *plan*: it decides, for each of the 979 tensors in a rank shard, which model
parameter it belongs to and what has to happen to it on the way.  It does not touch a model, allocate, or
dequantise anything - it produces a description that a loader can execute, and it is deliberately separate so
that *coverage* can be proven before any of that machinery exists.

The property worth testing is exhaustiveness: a loader that silently skips a tensor produces a model that runs
and answers, with one weight still holding its initialiser.  So anything this module does not recognise raises,
and the test asserts that every tensor in the real shard maps.

Destinations are named with sglang's DeepSeek-V4.1 module layout, which is what the loader will walk.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Iterator, Sequence

#: What has to happen to the prepared bytes before they can be assigned.
#:
#: ``direct`` - already the destination dtype and layout; copy as-is.
#: ``fp8_dequant`` - an FP8 weight paired with a per-channel scale; multiply and widen.
#: ``n128_stack`` - per-expert N256 storage to be restored and stacked onto the fused expert parameter.
#: ``vector`` - a one-dimensional tensor (norm weight, bias, sink, scalar) copied as-is.
TRANSFORMS = ("direct", "fp8_dequant", "n128_stack", "vector")


@dataclass(frozen=True)
class Assignment:
    """One prepared tensor and where it goes."""

    source: str
    destination: str
    transform: str


class UnmappedTensor(ValueError):
    """A prepared tensor that no rule claimed.

    Raised rather than skipped: an unassigned weight leaves the model silently wrong, and the whole point of
    this module is that such a tensor cannot pass unnoticed.
    """


# ``layers.<n>.<rest>``
_LAYER_RE = re.compile(r"^layers\.(\d+)\.(.+)$")

#: Attention projections stored as an FP8 weight plus a per-channel scale.  The prepared name is
#: ``layers.N.attn.<proj>.{weight,scale}``; sglang calls the same thing ``<proj>_weight`` / ``<proj>_scale``
#: when it is fused, but the prepared form is per-projection, which is what the loader will assign.
#: Attention projections stored as an FP8 weight plus a per-channel scale.  The prepared name is
#: ``layers.N.attn.<proj>.{weight,scale}``; the model keeps one parameter per projection, so both members of
#: the pair point at it and the loader pairs them.
_ATTN_FP8 = ("wq_a", "wq_b", "wkv", "wo_a", "wo_b")

#: The same FP8 pairing for the indexer, whose ``wk`` is a plain BF16 weight.
_INDEXER_FP8 = ("wq_b",)

#: Norms, sinks and biases, copied verbatim to the named parameter.
_LAYER_VECTOR = {
    # The decoder layer's attention module is ``self_attn``, not ``attn`` (deepseek_v4.py:2922), and the
    # model's own loader renames it (":6072").  §250-252 fixed the projection path and left this table on
    # the old prefix, which is why the audit still reported 202 "other" skips after shared experts closed.
    "attn.q_norm.weight": "self_attn.q_norm.weight",
    "attn.kv_norm.weight": "self_attn.kv_norm.weight",
    "attn.attn_sink": "self_attn.attn_sink",
    "attn_norm.weight": "input_layernorm.weight",
    "ffn_norm.weight": "post_attention_layernorm.weight",
    # ".ffn." -> ".mlp." and ".gate.bias" -> ".gate.e_score_correction_bias" are both in the model's
    # own rename chain (deepseek_v4.py:6071, 6077); the table above kept the checkpoint spelling.
    "ffn.gate.bias": "mlp.gate.e_score_correction_bias",
    "ffn.gate.bias_vl": "mlp.gate.e_score_correction_bias_vl",
}

#: The six ``hc_*`` scalars: one number per layer controlling the hyper-connections.
_HC_SCALARS = (
    "hc_attn_base",
    "hc_attn_fn",
    "hc_attn_scale",
    "hc_ffn_base",
    "hc_ffn_fn",
    "hc_ffn_scale",
)

#: Expert projections, handled by ``prepared_loader.stack_experts``.
_EXPERT_RE = re.compile(r"^(w13|w2)_(q16|s16)$")

#: Shared-expert projections: FP8 weight plus scale, like attention.
_SHARED = ("w1", "w2", "w3")


def plan_tensor(name: str) -> Assignment:
    """Decide where one prepared tensor goes, or raise.

    ``name`` is the tensor's key in the shard, e.g. ``layers.3.attn.wo_a.weight``.  Every family the real
    shard contains is covered - see ``tests/test_prepared_assignment.py``, which asserts full coverage rather
    than sampling it.
    """
    layer = _LAYER_RE.match(name)
    if layer is None:
        # The two top-level tensors no layer rule reaches.  Found by running the plan over every dense name in both
        # stages - head.weight and norm.weight were the only two nothing claimed (§189) - and they belong in this
        # branch, because a rule placed after it is unreachable: this is where the refusal is raised.
        if name == "norm.weight":
            return Assignment(name, name, "direct")
        if name == "head.weight":
            # The model's head is ``lm_head`` (deepseek_v4.py:6188-6198), not ``head``: the destination this rule used
            # to name did not resolve, so the resolver's filter dropped the tensor and the head stayed uninitialised -
            # all zeros, hence logits below a uniform guess (SERVING_PERFORMANCE.md 572).
            return Assignment(name, "lm_head.weight", "direct")
        if name == "embed.weight":
            return Assignment(name, "model.embed_tokens.weight", "direct")
        if name.startswith("vision."):
            return Assignment(name, "model.visual." + name[len("vision."):], "direct")
        if name.startswith("aligner."):
            return Assignment(name, "model.visual.aligner." + name[len("aligner."):], "direct")
        if name.startswith("image_"):
            return Assignment(name, "model.visual." + name, "vector")
        raise UnmappedTensor(f"{name}: no rule claims this tensor")

    index, rest = int(layer.group(1)), layer.group(2)
    base = f"model.layers.{index}"

    if rest in _LAYER_VECTOR:
        return Assignment(name, f"{base}.{_LAYER_VECTOR[rest]}", "vector")

    if rest in _HC_SCALARS:
        return Assignment(name, f"{base}.{rest}", "vector")

    if rest.startswith("attn."):
        # The model holds these as submodules - self.wq_a, self.wq_b, self.wkv, self.wo_a, self.wo_b,
        # self.compressor, self.indexer (models/deepseek_v4.py:1134-1451) - not as the fused
        # ``wo_a_weight`` attributes an earlier revision of this plan invented.  Those fused names
        # never resolved, so the loader skipped every attention projection, and the model served
        # noise from torch.empty (§248).
        #
        # The scale of an FP8 projection is a separate parameter, ``weight_scale_inv``, exactly as
        # the model's own loader renames it (deepseek_v4.py:6073-6074, 6083-6084).  Nothing is
        # dequantised at load time: the module keeps FP8 weights as FP8 plus that scale.
        tail = rest[len("attn."):]
        projection, _, leaf = tail.partition(".")
        if not leaf:
            # A bare scalar such as ``attn.attn_sink``.
            return Assignment(name, f"{base}.self_attn.{projection}", "vector")
        if projection in ("indexer", "compressor"):
            inner, _, inner_leaf = leaf.partition(".")
            if inner_leaf:
                dest_leaf = (
                    "weight_scale_inv" if inner_leaf == "scale" else inner_leaf
                )
                return Assignment(
                    name, f"{base}.self_attn.{projection}.{inner}.{dest_leaf}", "direct"
                )
            dest_leaf = "weight_scale_inv" if leaf == "scale" else leaf
            return Assignment(
                name, f"{base}.self_attn.{projection}.{dest_leaf}", "direct"
            )
        if projection == "wo_a" and leaf in ("weight", "scale"):
            # wo_a is the one projection whose parameter is bf16 here: it carries a weight_scale_inv only
            # when quantize_wo_a is on (deepseek_v4.py:1169-1170), and this deployment is not.  So the FP8
            # weight must be DEQUANTISED with its scale rather than copied - copying it writes the
            # quantised integers into a bf16 parameter (section 254).  Both sources share the destination;
            # assign's fp8_dequant path pairs them.
            return Assignment(name, f"{base}.self_attn.wo_a.weight", "fp8_dequant")
        if projection in ("wq_a", "wkv") and leaf in ("weight", "scale"):
            # SGLANG_OPT_FUSE_WQA_WKV defaults True (environ.py:1617), and then the layer builds ONE
            # ``wqkv_a`` (deepseek_v4.py:1126) instead of ``wq_a`` and ``wkv`` (:1134-1141).  The model's
            # loader fuses them as q-then-kv (``_fuse_deepseek_v4_wqkv_a_pair``, :6692), so these two
            # sources share that destination and are concatenated on axis 0 in that order - the same
            # shape of problem as gate_up_proj.
            dest_leaf = "weight_scale_inv" if leaf == "scale" else "weight"
            part = "wqkv_q" if projection == "wq_a" else "wqkv_kv"
            return Assignment(
                name, f"{base}.self_attn.wqkv_a.{dest_leaf}", part
            )
        if leaf not in ("weight", "scale"):
            raise UnmappedTensor(f"{name}: unrecognised attention tensor")
        if projection not in _ATTN_FP8:
            raise UnmappedTensor(f"{name}: unrecognised attention projection")
        dest_leaf = "weight_scale_inv" if leaf == "scale" else "weight"
        return Assignment(name, f"{base}.self_attn.{projection}.{dest_leaf}", "direct")

    if rest.startswith("engram."):
        tail = rest[len("engram."):]
        if tail in ("wkv.weight", "wkv.scale"):
            dest_leaf = "weight_scale_inv" if tail.endswith("scale") else "weight"
            return Assignment(name, f"{base}.engram.wkv.{dest_leaf}", "direct")
        if tail in ("k_weight", "q_weight"):
            return Assignment(name, f"{base}.engram.{tail}", "direct")
        raise UnmappedTensor(f"{name}: unrecognised engram tensor")

    if rest.startswith("ffn.shared_experts."):
        tail = rest[len("ffn.shared_experts."):]
        projection, _, leaf = tail.partition(".")
        if projection in _SHARED and leaf in ("weight", "scale"):
            # Shared experts are NOT fused into the routed expert plane here: under EP the model logs
            # "the fused shared expert cannot be appended to the routed weight tensor ... fusion
            # optimization is disabled" (section 251).  They stay a DeepseekV2MLP whose projections are
            # the fused gate_up_proj (MergedColumnParallelLinear, deepseek_v2.py:273) and down_proj (:282).
            #
            # w1 and w3 share the gate_up_proj destination and are concatenated on axis 0 in that order,
            # which is what DEEPSEEK_V4_STACKED_PARAMS_MAPPING states (gate_proj <- w1 index 0, up_proj
            # <- w3 index 1).  The transform names the part so assign can tell the pair from the
            # ordinary one-source case.
            dest_leaf = "weight_scale_inv" if leaf == "scale" else "weight"
            if projection == "w2":
                return Assignment(
                    name,
                    f"{base}.mlp.shared_experts.down_proj.{dest_leaf}",
                    "direct",
                )
            part = "gate_up_w1" if projection == "w1" else "gate_up_w3"
            return Assignment(
                name,
                f"{base}.mlp.shared_experts.gate_up_proj.{dest_leaf}",
                part,
            )
        raise UnmappedTensor(f"{name}: unrecognised shared-expert tensor")

    # The checkpoint names this sub-module ``ffn``; the model builds it as ``mlp`` (models/deepseek_v4.py:2942 builds
    # ``self.mlp = DeepseekV2MoE``).  Only the sub-module destinations change - ``ffn_norm`` is a sibling attribute of
    # the decoder layer and its name already matches (§194).
    if rest.startswith("ffn.experts."):
        match = _EXPERT_RE.match(rest[len("ffn.experts."):])
        if match:
            # Four separate parameters, not two: the layer holds w13_weight and w13_weight_scale as siblings
            # (layers/moe/flashinfer_megamoe.py:235), and likewise for w2.  An earlier revision sent both halves
            # of a pair to one destination, which no parameter can hold - a weight of (384, 2304, 2560) and a
            # scale of (384, 2304, 160) are different attributes.
            projection, kind = match.group(1), match.group(2)
            leaf = "weight" if kind == "q16" else "weight_scale_inv"
            return Assignment(name, f"{base}.mlp.experts.{projection}_{leaf}", "n128_stack")
        raise UnmappedTensor(f"{name}: unrecognised expert tensor")

    if rest == "ffn.gate.weight":
        return Assignment(name, f"{base}.mlp.gate.weight", "direct")

    raise UnmappedTensor(f"{name}: unrecognised layer tensor")


def plan(header: Sequence[str]) -> list[Assignment]:
    """Plan every tensor, raising on the first one nothing claims."""
    return [plan_tensor(name) for name in header]


def summarise(assignments: Sequence[Assignment]) -> dict[str, int]:
    """Count assignments per transform, for a loader's startup log and for the coverage test."""
    counts: dict[str, int] = {}
    for item in assignments:
        counts[item.transform] = counts.get(item.transform, 0) + 1
    return dict(sorted(counts.items()))


def duplicates(assignments: Sequence[Assignment]) -> dict[str, list[str]]:
    """Destinations claimed more than once.

    Two sources legitimately share one destination - an FP8 weight and its scale - so this reports rather than
    raises, and the loader decides whether a given pair is the expected one.
    """
    by_dest: dict[str, list[str]] = {}
    for item in assignments:
        by_dest.setdefault(item.destination, []).append(item.source)
    return {k: v for k, v in by_dest.items() if len(v) > 1}
