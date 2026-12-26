#!/usr/bin/env python3
"""Assemble a decoder layer from the pieces that were verified separately.

The layer is:

    y1, post1, comb1 = hc_pre(h, attn_*)          the residual wrapper's pre
    n1               = attention_norm(y1)
    attn_out         = attention_block(n1)
    h2               = hc_post(attn_out, h, post1, comb1)
    ...              and the same again around the MoE half

The wrapper is not called twice in sequence: its pre and post are separated by
the sublayer each time, which is why the sublayer is what produces the
wrapper's `value`.

The attention block's nodes are lifted from `recipe_attention_block.spec` and
the MoE's from `recipe_moe_half.spec`, with their entry and exit tensors
renamed onto the norms' outputs and the wrapper's `value`. **Every other tensor
name in a lifted piece is prefixed**, because the two pieces otherwise collide:
both declare a tensor called `flat`, meaning different things at different
widths, and concatenating the node lists merges them into one tensor that
satisfies neither.

That collision is worth naming because it is silent. The first assembled layer
had the attention tail's `concat -> flat` write into the MoE's 6912-wide `flat`
instead of its own 8192-wide one; the graph still balanced, every node still
had a producer, and only `validate_declaration.py` noticed, on the final gemm.

    python build_layer_spec.py > recipe_layer.spec
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

T, C, H = 1, 4, 5120
FLAT = C * H


SPEC_HEADER = ""  # each stage builder supplies its own.

#: The stage boundaries, matching where the model puts torch between kernels.
#:
#:   1  hc_pre(attn) + input_layernorm + q/kv projection + rope -> qr, query, kv
#:      torch: _compress, _select, index_select and cat -> cache, indices
#:   2  sparse attention + output tail + hc_post(attn) + hc_pre(ffn) + norm
#:      torch: the router's logits and topk -> expert_ids, router_weights
#:   3  the MoE expert + hc_post(ffn)
#:
#: These are not a partitioning choice. Stage 1 must end at `qr` because
#: `_select` takes it, and stage 2 must end at the MoE's input because the
#: router's topk does. Splitting anywhere else reintroduces the cycle.
STAGES = 3


def sl(starts: list[int], ends: list[int]) -> str:
    return " ".join(
        "i32=%d" % v for v in [0, 1, 2, 3, 4] + starts + ends + [1, 1, 1, 1, 1]
    )


class Spec:
    def __init__(self) -> None:
        self.tensors: list[str] = []
        self.nodes: list[str] = []
        self.section = 4

    def tensor(self, name: str, shape: str, dtype: str) -> str:
        self.tensors.append(
            f"tensor {name.ljust(16)} {shape.ljust(22)} {dtype.ljust(4)} {self.section}"
        )
        self.section += 1
        return name

    def node(self, line: str) -> None:
        self.nodes.append(line)

    def render(self) -> str:
        """The spec text, with every tensor's section renumbered from 4.

        The renumbering walks `tensors`, so anything a lifted piece contributes
        has to be in that list -- a section number carried over from another
        spec collides with one of ours and aliases two tensors into one.
        """
        lines, section = [], 4
        for line in self.tensors:
            parts = line.split()
            parts[-1] = str(section)
            section += 1
            lines.append(" ".join(parts))
        return "\n".join(lines) + "\n\n" + "\n".join(self.nodes) + "\n"


def lift(
    path: str,
    prefix: str,
    rename: dict[str, str],
    drop: set[str],
) -> tuple[list[str], list[str]]:
    """One piece's declarations, every name prefixed, entry/exit renamed.

    `drop` names the tensors the piece takes from outside -- the entry
    tensors renamed onto the norms' outputs. They must not be declared
    again here, and leaving them in produces a duplicate name that folds
    two different tensors into one.
    """
    text = Path(path).read_text().splitlines()
    names = set()
    for line in text:
        s = line.strip()
        if s.startswith("tensor "):
            names.add(s.split()[1])

    def mapped(name: str) -> str:
        if name in rename:
            return rename[name]
        # A name with a dot is already a layer-relative model path -- the lift's
        # collision prefix would stop aot_step._resolve from reaching it, and
        # `a_weights.wq_a` is not a field of anything.
        if "." in name:
            return name
        return prefix + name

    tensors, nodes = [], []
    for line in text:
        s = line.strip()
        if s.startswith("tensor "):
            parts = s.split()
            if parts[1] in drop:
                continue
            parts[1] = mapped(parts[1])
            tensors.append(" ".join(parts))
        elif s.startswith("node "):
            # Longest names first, so a prefix does not clobber a longer name
            # that starts with it.
            for name in sorted(names, key=len, reverse=True):
                s = re.sub(rf"(?<![\w]){re.escape(name)}(?![\w])", mapped(name), s)
            nodes.append(s)
    return tensors, nodes


def wrapper_pre(S: Spec, p: str, x: str, fn: str, scale: str, base: str,
                pre_mix: str | None = None):
    """hc_pre's custom chain and its collapse. Returns (y, post, comb).

    **`pre_mix` is the delay in the Hyper-Connections stream.** The reference's
    `Block.forward` derives the gates from *this* sublayer's input:

        attn_pre, attn_post, attn_comb = self.hc_mixes(x, self.hc_attn_fn, ...)
        x = self.hc_pre(x, pre_mix)      # <- the PREVIOUS layer's ffn_pre

    and says so in its docstring: "The coefficients a sublayer computes are used
    by the *next* one." So the gates are per-layer and the collapse is not.

    When `pre_mix` is None the collapse uses this sublayer's own `pre`, which is
    the one-step-short version this file used to build.
    """
    def g(n: str) -> str:
        return f"{p}_{n}"

    S.tensor(g("flat"), f"{T}x{FLAT}", "bf16")
    S.tensor(g("control"), f"{T}x25", "f32")
    S.tensor(g("projection"), f"{T}x24", "f32")
    S.tensor(g("rrms"), f"{T}x1", "f32")
    S.tensor(g("gates"), f"{T}x24", "f32")
    S.tensor(g("pre"), f"{T}x{C}", "f32")
    S.tensor(g("post"), f"{T}x{C}", "f32")
    S.tensor(g("comb16"), f"{T}x16", "f32")
    S.tensor(g("comb_out"), f"{T}x16", "f32")
    S.tensor(g("comb"), f"{T}x{C}x{C}", "f32")
    S.tensor(g("x_f32"), f"{T}x{C}x{H}", "f32")
    S.tensor(g("pre3"), f"{T}x{C}x1", "f32")
    S.tensor(g("weighted"), f"{T}x{C}x{H}", "f32")
    S.tensor(g("ones"), f"{T}x1x{C}", "f32")
    S.tensor(g("collapsed_f32"), f"{T}x1x{H}", "f32")
    S.tensor(g("collapsed2"), f"{T}x{H}", "f32")
    S.tensor(g("y"), f"{T}x{H}", "bf16")

    S.node(f"node reshape          {x} -> {g('flat')}")
    S.node(
        "node custom_deepseek_v41_control_gemv_rrms_bf16_gaudi2 "
        f"{g('flat')},{fn} -> {g('control')} f32=1e-20 f32=4.8828125e-05"
    )
    # control is (projection | rrms), 25 wide.
    S.node(f"node slice {g('control')} -> {g('projection')} {sl([0]*5, [24,1,0,0,0])}")
    S.node(f"node slice {g('control')} -> {g('rrms')}       {sl([24,0,0,0,0], [25,1,0,0,0])}")
    S.node(
        "node custom_deepseek_v41_mhc_gates_f32_gaudi2 "
        f"{g('projection')},{g('rrms')},{scale},{base} -> {g('gates')}"
    )
    # gates is (pre | post | comb), 24 wide. Slicing `pre` from `control`
    # instead compiles and is wrong by 1.7 relative -- both are four columns
    # from zero.
    S.node(f"node slice {g('gates')} -> {g('pre')}    {sl([0]*5, [C,1,0,0,0])}")
    S.node(f"node slice {g('gates')} -> {g('post')}   {sl([C,0,0,0,0], [2*C,1,0,0,0])}")
    S.node(f"node slice {g('gates')} -> {g('comb16')} {sl([2*C,0,0,0,0], [24,1,0,0,0])}")
    S.node(f"node custom_deepseek_v4_sinkhorn4_gaudi2 {g('comb16')} -> {g('comb_out')}")
    S.node(f"node reshape          {g('comb_out')} -> {g('comb')}")
    S.node(f"node cast_bf16_to_f32 {x} -> {g('x_f32')}")
    # The collapse's mix: the caller's delayed one when given, else this
    # sublayer's own pre.
    S.node(f"node reshape          {pre_mix or g('pre')} -> {g('pre3')}")
    S.node(f"node mult_fwd_f32     {g('x_f32')},{g('pre3')} -> {g('weighted')}")
    S.node(f"node batch_gemm       {g('ones')},{g('weighted')} -> {g('collapsed_f32')}  u8=0 u8=0")
    S.node(f"node reshape          {g('collapsed_f32')} -> {g('collapsed2')}")
    S.node(f"node cast_f32_to_bf16 {g('collapsed2')} -> {g('y')}")
    return g("y"), g("post"), g("comb")


def wrapper_post(
    S: Spec, p: str, value: str, x: str, post: str, comb: str,
    value_is_f32: bool = False,
) -> str:
    """hc_post. `value_is_f32` when the sublayer already returns f32.

    The attention block returns bf16 and the expert's accumulate returns
    f32. Casting the f32 one up to bf16 first only to cast it back does not
    compile -- the compiler refuses a cast whose input is more precise than
    the node requires -- so the dtype is handled here rather than by a
    wrapper cast.
    """
    def g(n: str) -> str:
        return f"{p}_{n}"

    S.tensor(g("value_f32"), f"{T}x{H}", "f32")
    S.tensor(g("value3"), f"{T}x1x{H}", "f32")
    S.tensor(g("value_b"), f"{T}x{C}x{H}", "f32")
    S.tensor(g("post3"), f"{T}x{C}x1", "f32")
    S.tensor(g("scaled"), f"{T}x{C}x{H}", "f32")
    S.tensor(g("x_f32"), f"{T}x{C}x{H}", "f32")
    S.tensor(g("mixed"), f"{T}x{C}x{H}", "f32")
    S.tensor(g("summed"), f"{T}x{C}x{H}", "f32")
    S.tensor(g("h_out"), f"{T}x{C}x{H}", "bf16")

    if value_is_f32:
        S.node(f"node reshape          {value} -> {g('value_f32')}")
    else:
        S.node(f"node cast_bf16_to_f32 {value} -> {g('value_f32')}")
    S.node(f"node reshape          {g('value_f32')} -> {g('value3')}")
    S.node(f"node broadcast        {g('value3')} -> {g('value_b')}")
    S.node(f"node reshape          {post} -> {g('post3')}")
    S.node(f"node mult_fwd_f32     {g('value_b')},{g('post3')} -> {g('scaled')}")
    S.node(f"node cast_bf16_to_f32 {x} -> {g('x_f32')}")
    # transpose_a: comb[c, c'] against residual[c'] needs A as [M, K].
    S.node(f"node batch_gemm       {comb},{g('x_f32')} -> {g('mixed')}   u8=1 u8=0")
    S.node(f"node add_fwd_f32      {g('scaled')},{g('mixed')} -> {g('summed')}")
    S.node(f"node cast_f32_to_bf16 {g('summed')} -> {g('h_out')}")
    return g("h_out")


def main() -> int:
    here = Path(__file__).resolve().parent
    S = Spec()
    S.tensor("h", f"{T}x{C}x{H}", "bf16")
    # The mHC control weights are module attributes named hc_attn_* / hc_ffn_*,
    # not parameters, so the name is an attribute path the resolver walks.
    for p, attr in (("attn", "attn"), ("ffn", "ffn")):
        S.tensor(f"hc_{attr}_fn", f"24x{FLAT}", "f32")
        S.tensor(f"hc_{attr}_scale", "3", "f32")
        S.tensor(f"hc_{attr}_base", "24", "f32")
    S.tensor("input_layernorm.weight", f"{H}", "bf16")
    S.tensor("post_attention_layernorm.weight", f"{H}", "bf16")

    y1, post1, comb1 = wrapper_pre(S, "pa", "h", "hc_attn_fn", "hc_attn_scale", "hc_attn_base")
    S.tensor("n1", f"{T}x{H}", "bf16")
    S.node(f"node custom_deepseek_v41_attention_norm_bf16_gaudi2 {y1},input_layernorm.weight -> n1 f32=1e-20")

    att_t, att_n = lift(str(here / "recipe_attention_block.spec"), "a_",
                        {"hidden_states": "n1", "out": "attn_out",
                         # State the seam supplies, named as the seam expects
                         # rather than under the lift's collision prefix.
                         "positions": "positions", "native_table": "native_table",
                         "rope_table": "rope_table", "cache": "cache",
                         "indices": "indices", "scale": "scale"},
                        drop={"hidden_states"})
    # Into S.tensors, not S.nodes: the renumbering pass below walks that list,
    # and a lifted tensor that keeps its own spec's section number collides
    # with one of ours and aliases two different tensors into one section.
    for line in att_t:
        S.tensors.append(line)
    # renumber after the lift
    S.nodes.extend(att_n)
    h2 = wrapper_post(S, "qa", "attn_out", "h", post1, comb1)

    y2, post2, comb2 = wrapper_pre(S, "pf", h2, "hc_ffn_fn", "hc_ffn_scale", "hc_ffn_base")
    S.tensor("n2", f"{T}x{H}", "bf16")
    S.node(f"node custom_deepseek_v41_attention_norm_bf16_gaudi2 {y2},post_attention_layernorm.weight -> n2 f32=1e-20")

    # The MoE's activation input is `hidden_states`, which the layer's
    # post_attention_layernorm produces. It was `x` when the MoE half did its
    # own norm; that prologue is gone, and with it the duplicate norm.
    moe_t, moe_n = lift(str(here / "recipe_moe_half.spec"), "m_",
                        {"hidden_states": "n2", "sum5": "moe_out",
                         # The router's topk is _ordered_routing (torch), so
                         # these arrive from the seam like the attention's cache.
                         "expert_ids": "expert_ids",
                         "router_weights": "router_weights"},
                        drop={"hidden_states"})
    for line in moe_t:
        S.tensors.append(line)
    S.nodes.extend(moe_n)
    h3 = wrapper_post(S, "qf", "moe_out", h2, post2, comb2, value_is_f32=True)

    # Renumber every tensor section sequentially now that all pieces are in.
    lines, section = [], 4
    for line in S.tensors:
        parts = line.split()
        parts[-1] = str(section)
        section += 1
        lines.append(" ".join(parts))

    header = (
        "# A whole DeepSeek-V4.1 decoder layer, assembled from verified pieces.\n"
        "# Generated by build_layer_spec.py -- edit that, not this.\n"
        "#\n"
        "#   y1,post1,comb1 = hc_pre(h, attn_*)\n"
        "#   n1             = attention_norm(y1)\n"
        "#   attn_out       = attention_block(n1)\n"
        "#   h2             = hc_post(attn_out, h, post1, comb1)\n"
        "#   ...            the same again around the MoE half\n"
        "#\n"
        "# The wrapper's pre and post are separated by the sublayer rather than\n"
        "# called twice in sequence, which is why the sublayer produces the\n"
        "# wrapper's `value`.\n"
        "#\n"
        "# tokens=1, copies=4, hidden=5120. Shapes are TORCH order.\n\n"
    )
    sys.stdout.write(header + "\n".join(lines) + "\n\n" + "\n".join(S.nodes) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
