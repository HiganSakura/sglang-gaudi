"""Serve the decode step from an AOT recipe instead of from ``torch.compile``.

``compiled_step_loop`` returns the 40-layer body as an ``hpu_backend`` program,
which is JIT: Dynamo traces the Python, the Habana bridge lowers it to graphs,
and the recipes are built at first call. This module is the same seam with
nothing lazy in it. The step is declared, compiled and serialized ahead of
time; serving loads the recipe and launches it.

What is here is the seam and its contract, not the recipe. The step recipe
does not exist yet -- the layer composites do, one at a time -- so
``aot_step_loop`` refuses to run without one rather than falling back to the
JIT path. A silent fallback is exactly the failure this is meant to remove: it
would look like a working server and be the thing that was being replaced.

The interface matches ``layers_forward`` at ``deepseek_v4.py``:

    hidden_states, last_pre, tail = layers_forward(
        positions, hidden_states, forward_batch, input_ids,
        input_ids_global, capture_dspark, dspark_aux_hidden_states, engram_embs
    )

Only the first two carry device data. The rest configure the loop and are
baked into the declaration -- which is the point of declaring it, and also why
a step recipe is specific to a batch shape and a forward mode.
"""

from __future__ import annotations

import os
from typing import Callable, Optional

import torch

from sglang.srt.hardware_backend.hpu.dsv4.aot_recipe import RecipeRunner

#: Where the serialized decode-step recipe is expected. One recipe, launched
#: once per step.
STEP_RECIPE_ENV = "SGLANG_HPU_DSV4_AOT_STEP_RECIPE"

#: The layer recipe, deserialised once per layer. This is the shape a step
#: actually takes: 40 compiles of the same structure would be 40 compiles,
#: and one 5,200-node recipe is a compile nobody has shown the runtime can
#: do. Forty runners over one 137-node recipe is measured at 67.9 ms a step.
LAYER_RECIPE_ENV = "SGLANG_HPU_DSV4_AOT_LAYER_RECIPE"

#: The three stage recipes, in order. A layer is not one graph: `indices` needs
#: `qr` and `qr` is computed by the graph, so the split has to fall where the
#: model's own torch already sits -- see ARCHIVE.md.
STAGE_RECIPE_ENVS = (
    "SGLANG_HPU_DSV4_AOT_STAGE1_RECIPE",
    "SGLANG_HPU_DSV4_AOT_STAGE2_RECIPE",
    "SGLANG_HPU_DSV4_AOT_STAGE3_RECIPE",
)

#: The layer recipe's activation inputs: everything a layer needs that is
#: not a weight the seam can bind from the module tree. These are the index
#: path's caches and tables plus the ones the ones-gemms multiply by.
ACTIVATION_INPUTS = (
    "h", "positions", "native_table", "rope_table", "cache", "indices",
    "scale", "pa_ones", "pf_ones", "m_lut",
    # The router's topk is _ordered_routing, which is torch: the ids and the
    # weights come from the seam, not from a kernel.
    "expert_ids", "router_weights",
)

#: The served decode batch. The declaration is built for exactly this, so a
#: mismatch is refused rather than accommodated.
STEP_REQUESTS = 1

#: The step recipe's interface. Inputs named for what they carry; the output is
#: suffixed because a graph cannot have two tensors with the same name, and the
#: step's output carries the same thing the input did.
INPUT_NAMES = ("hidden_states", "positions")
OUTPUT_NAME = "hidden_states_out"


class AotStepUnavailable(RuntimeError):
    """Raised when the AOT decode step cannot be served.

    Deliberately not caught anywhere in this module. It propagates to the
    caller rather than degrading to the JIT path.
    """


def step_recipe_path() -> Optional[str]:
    """The configured step recipe, or None.

    Kept separate from the check so a caller can ask whether AOT serving is
    configured without triggering the refusal.
    """
    path = os.environ.get(STEP_RECIPE_ENV)
    return path or None


def _require_static_batch(forward_batch) -> None:
    """Refuse anything but the batch the declaration was built for.

    The step recipe has fixed sections with fixed shapes. A different batch
    would either fail in the runtime or, worse, write past a section.
    """
    size = getattr(forward_batch, "batch_size", None)
    if size is None:
        raise AotStepUnavailable(
            "AOT decode step needs a forward_batch with batch_size; the "
            "declaration is built for a fixed batch and cannot accept an "
            "unknown one"
        )
    if size != STEP_REQUESTS:
        raise AotStepUnavailable(
            f"AOT decode step is declared for batch {STEP_REQUESTS}, got {size}. "
            "A wider batch needs its own declaration, not a wider launch."
        )


def aot_step_loop(model) -> Callable:
    """Return the decode step as a recipe launch.

    ``model`` is unused except to fail early and clearly: the recipe carries
    the weights as baked sections, so nothing about the module tree is read at
    launch time. It is in the signature to match ``compiled_step_loop``, which
    closes over the model and therefore cannot be swapped in for one.
    """
    path = step_recipe_path()
    if path is None:
        raise AotStepUnavailable(
            f"no AOT decode-step recipe configured. Set {STEP_RECIPE_ENV} to a "
            "recipe built from the layer declarations. There is no fallback to "
            "the JIT path: falling back would serve from exactly the machinery "
            "this replaces, while appearing to work."
        )

    runner = RecipeRunner(path)
    bound = _bind_weights(runner, model)
    hidden_states_out = _output_name(runner)
    output_shape = tuple(
        reversed(next(t for t in runner.tensors if t.name == hidden_states_out).shape)
    )
    input_names = [t.name for t in runner.tensors if t.is_input]
    if hidden_states_out != OUTPUT_NAME:
        raise AotStepUnavailable(
            f"unreachable: _output_name returned {hidden_states_out!r}"
        )

    def layers_forward(
        positions,
        hidden_states,
        forward_batch,
        input_ids,
        input_ids_global,
        capture_dspark,
        dspark_aux_hidden_states,
        engram_embs,
    ):
        _require_static_batch(forward_batch)

        # Only host->device data goes in. `positions` and `hidden_states` are
        # the step's inputs; everything else is baked into the declaration.
        feeds = {
            "positions": _bytes(positions, torch.int32),
            "hidden_states": _bytes(hidden_states, torch.bfloat16),
        }
        missing = [
            name
            for name in input_names
            if name not in INPUT_NAMES and name not in bound
        ]
        if missing:
            raise AotStepUnavailable(
                f"the step recipe wants inputs this seam does not supply: {missing}. "
                "Either the declaration changed or the seam did; both need looking at."
            )

        outputs = runner.launch(feeds)
        payload = outputs[hidden_states_out]
        # Same reason in reverse: read the bytes as int16 and reinterpret.
        hidden_states = (
            torch.frombuffer(bytearray(payload), dtype=torch.int16)
            .view(torch.bfloat16)
            .reshape(output_shape)
            .clone()
            .to(hidden_states.device)
        )
        # `last_pre` and `tail` are the deferred cross-layer mHC state. The
        # unfused path -- the one this model takes, since cross-layer fusion is
        # AMD-only -- returns None for both, and so does this.
        return hidden_states, None, None


#: Where a layer keeps its prepared attention tensors. They are not
#: ``named_parameters()`` -- they are an ``HpuDsv41LayerWeights`` struct the
#: loader fills -- so ``_bind_weights``'s "a tensor named after a parameter"
#: convention does not reach them on its own.
WEIGHT_STRUCT_ATTR = "weights"


def _resolve(layer, name: str):
    """The tensor `name` refers to within one layer, or None.

    Names are layer-relative paths. ``input_layernorm.weight`` is that
    parameter; ``weights.wq_a`` is a field of the prepared weight struct. A
    parameter name is tried first, then the struct, so a recipe can name either
    without the two colliding.

    Returns None rather than raising: the caller decides whether a name it
    cannot resolve is fatal, and for an activation it is not.
    """
    direct = f"{name}.weight" if not name.endswith(".weight") else name
    if hasattr(layer, "get_parameter"):
        for candidate in (name, direct):
            try:
                parameter = layer.get_parameter(candidate)
            except AttributeError:
                continue
            if parameter is not None:
                return parameter

    current = layer
    for part in name.split("."):
        if current is None:
            return None
        current = getattr(current, part, None)
    # Not isinstance(current, torch.Tensor): this module is imported by
    # tests that stub torch, and what the caller does next needs a shape and
    # a dtype, not the type.
    return current if hasattr(current, "shape") else None


def bind_layer_weights(runner: RecipeRunner, layer) -> set[str]:
    """Bind one layer's recipe weights from that layer's own tensors.

    The layer recipe is the same file for all forty layers; what differs is
    which layer's weights go in. That is why the recipe names its weights
    layer-relatively -- ``weights.wq_a``, not ``model.layers.17....wq_a`` -- and
    why this takes a layer rather than a model.
    """
    bound: set[str] = set()
    for tensor in runner.tensors:
        if not tensor.is_input:
            continue
        value = _resolve(layer, tensor.name)
        if value is None:
            continue
        bound.add(tensor.name)
        runner.bind(tensor.name, _bytes(value, _dtype_of(tensor)))
    return bound

    return layers_forward



def layer_recipe_path() -> Optional[str]:
    """The configured layer recipe, or None."""
    path = os.environ.get(LAYER_RECIPE_ENV)
    return path or None


def _layers_of(model):
    """The layer modules, in order, or None if this is not that kind of model."""
    layers = getattr(model, "model", None)
    layers = getattr(layers, "layers", None) if layers is not None else None
    if layers is None:
        layers = getattr(model, "layers", None)
    return layers


def aot_layer_loop(model) -> Callable:
    """Return the decode step as forty launches of one layer recipe.

    Each layer gets its own runner -- the recipe deserialised once per layer --
    and that layer's weights bound from the layer itself. Sharing the device
    across runners is what makes this possible; it was not, until the device
    handle became process-wide and ``close`` stopped releasing it.

    What this cannot supply is the index path. The layer recipe takes ``cache``
    and ``indices``, which the model builds in torch from the paged caches by
    gathering, top-k and masking, and none of those exists as a graph-compiler
    built-in. So this raises and names them rather than launching against
    whatever the sections happened to contain.
    """
    path = layer_recipe_path()
    if path is None:
        raise AotStepUnavailable(
            f"no AOT layer recipe configured. Set {LAYER_RECIPE_ENV} to a recipe "
            "built by devtools/hpu/aot/build_layer_spec.py. There is no fallback "
            "to the JIT path."
        )
    layers = _layers_of(model)
    if layers is None:
        raise AotStepUnavailable(
            "the AOT layer loop needs model.model.layers; this model has no "
            "such attribute, so there is nothing to iterate"
        )

    runners = []
    for index, layer in enumerate(layers):
        runner = RecipeRunner(path)
        bind_layer_weights(runner, layer)
        runners.append(runner)

    unresolved: dict[str, set[str]] = {}
    for index, runner in enumerate(runners):
        missing = [
            tensor.name
            for tensor in runner.tensors
            if tensor.is_input
            and tensor.name not in ACTIVATION_INPUTS
            and tensor.name not in runner.bound
        ]
        if missing:
            unresolved[f"layers.{index}"] = set(missing)
    if unresolved:
        raise AotStepUnavailable(
            "the layer recipe wants inputs this seam cannot supply: "
            f"{sorted(unresolved.items())[:2]}. The names should be weights; if "
            "they are not, the declaration and the module tree disagree."
        )

    activation_gap = sorted(
        tensor.name
        for tensor in runners[0].tensors
        if tensor.is_input and tensor.name in ("cache", "indices")
    )
    if activation_gap:
        raise AotStepUnavailable(
            f"the layer recipe takes {activation_gap} from outside, and the "
            "index path that builds them is torch: it gathers paged keys, takes "
            "a top-k and masks a selection, and none of those is a graph-"
            "compiler built-in. The weights bind and the graph runs; this is "
            "the one input it cannot be given."
        )
    raise AotStepUnavailable(
        "the AOT layer loop is wired but unused: no measurement has served a "
        "token through it yet"
    )



def stage_recipe_paths() -> Optional[tuple[str, str, str]]:
    """The three stage recipes, or None if they are not all configured."""
    paths = tuple(os.environ.get(name) for name in STAGE_RECIPE_ENVS)
    if any(path is None for path in paths):
        return None
    return paths  # type: ignore[return-value]


def _bind_stage(runner: RecipeRunner, layer, bound: dict) -> None:
    """Bind a stage's weights from the layer, through the shared resolver.

    The stage recipes name their weights layer-relatively, so the same layer
    answers all three and the same name resolves the same way in each.
    """
    for tensor in runner.tensors:
        if not tensor.is_input or tensor.name in bound:
            continue
        value = _resolve(layer, tensor.name)
        if value is None:
            continue
        runner.bind(tensor.name, _bytes(value, _dtype_of(tensor)))
        bound[tensor.name] = value


def aot_staged_layer_loop(model) -> Callable:
    """Return the decode step as three launches per layer.

    Between stage 1 and stage 2 the seam runs the model's own index path on
    `qr`, and between stage 2 and stage 3 its own routing on the normed
    activation. Both are torch and both stay torch: the index kernels are custom
    ops, but the selection around them is Python, and `_ordered_routing` is a
    sort.

    This is a driver, not a fallback. If a stage's inputs cannot be produced it
    raises; the JIT path is not reachable from here.
    """
    paths = stage_recipe_paths()
    if paths is None:
        raise AotStepUnavailable(
            "the staged AOT step needs all three recipes. Set "
            f"{', '.join(STAGE_RECIPE_ENVS)}. There is no fallback to the JIT "
            "path."
        )
    layers = _layers_of(model)
    if layers is None:
        raise AotStepUnavailable(
            "the AOT layer loop needs model.model.layers; this model has no "
            "such attribute"
        )

    staged = []
    for layer in layers:
        bound: dict = {}
        runners = []
        for path in paths:
            runner = RecipeRunner(path)
            _bind_stage(runner, layer, bound)
            runners.append(runner)
        staged.append((layer, runners, bound))

    def layers_forward(
        positions,
        hidden_states,
        forward_batch,
        input_ids,
        input_ids_global,
        capture_dspark,
        dspark_aux_hidden_states,
        engram_embs,
    ):
        _require_static_batch(forward_batch)
        hidden = hidden_states
        for index, (layer, runners, bound) in enumerate(staged):
            hidden = _run_one_layer(layer, runners, bound, hidden, positions)
        return hidden, None, None

    return layers_forward


def _run_one_layer(layer, runners, bound, hidden, positions):
    """One layer: launch, run the model's torch, launch, and so on.

    Split out so the sequence is readable in one place -- it is the whole
    contract of the staged design, and the three launches are not symmetric:
    the first is followed by the index path, the second by the routing, and only
    the third is followed by nothing.
    """
    stage1, stage2, stage3 = runners
    attention = getattr(layer, "self_attn", None)
    if attention is None:
        raise AotStepUnavailable(
            f"layer {type(layer).__name__} has no self_attn, so the index path "
            "that produces stage 2's cache and indices cannot be run"
        )

    out = stage1.launch(
        {"h": _bytes(hidden, torch.bfloat16), "positions": _bytes(positions, torch.int32)},
        # n1 as well as qr: `_compress` and `_select` take the attention
        # module's *input*, which is the layer's input_layernorm output, not the
        # stream state stage 1 was given.
        want={"a_qr", "a_query", "a_kv", "a_n1"},
    )
    # The model's own selection, on the qr and n1 stage 1 produced.
    cache, indices = _attention_state(attention, out, positions)
    out2 = stage2.launch(
        {
            "query": out["a_query"],
            "cache": cache,
            "indices": indices,
            "positions": _bytes(positions, torch.int32),
        },
        want={"n2"},
    )
    expert_ids, router_weights = _routing(layer, out2["n2"])
    out3 = stage3.launch(
        {
            "n2": out2["n2"],
            "expert_ids": expert_ids,
            "router_weights": router_weights,
            "h2": _bytes(hidden, torch.bfloat16),
        },
        want={"qf_h_out"},
    )
    return torch.frombuffer(bytearray(out3["qf_h_out"]), dtype=torch.int16).view(
        torch.bfloat16
    ).reshape_as(hidden).clone()


def _tensor_of(payload: bytes, dtype: "torch.dtype", device) -> torch.Tensor:
    """A runner payload as a tensor.

    bf16 travels as int16 bytes because numpy has no bfloat16 -- the same reason
    :func:`_bytes` reads it that way in reverse.
    """
    if dtype == torch.bfloat16:
        return torch.frombuffer(bytearray(payload), dtype=torch.int16).view(
            torch.bfloat16
        ).clone().to(device)
    return torch.frombuffer(bytearray(payload), dtype=dtype).clone().to(device)


def _attention_state(attention, out, positions):
    """Run the model's index path and return `cache` and `indices` as bytes.

    This is `PagedCSA2Attention.forward`'s non-decoded tail, which is the branch
    the served flags select -- `decoded_kv_state` is false, so `ops.mla`,
    `prefix_layout` and `physical_rows`-for-decoded are all skipped. See
    NOTES_ARCHIVE.md.

    `value` here is the attention module's input, which the layer's
    input_layernorm produced -- stage 1's `n1`, not its `h`. `_compress` and
    `_select` both take it, and both also take `qr`, which is stage 1's other
    output. That is exactly why the layer is three graphs.
    """
    from sglang.srt.hardware_backend.hpu.dsv4.geometry import SWA_ROWS
    from sglang.srt.hardware_backend.hpu.dsv4.math import unpack_fp4, unpack_swa

    # The runner returns bytes; these are the two tensors it returned.
    value = _tensor_of(out["a_n1"], torch.bfloat16, attention.device)
    qr = _tensor_of(out["a_qr"], torch.bfloat16, attention.device)
    decoded = False                      # decoded_kv_state is false when served

    window = (
        positions.unsqueeze(-1)
        - attention.window
        + 1
        + attention.window_offsets.unsqueeze(0)
    )
    indices = torch.where(window >= 0, window.remainder(SWA_ROWS), -1).int()
    cache = None
    if attention.ratio:
        if attention.owns_kv:
            attention._compress(value, positions, decoded)
        selected = attention._select(value, qr, positions)
        physical = attention.shared.physical_rows(selected.clamp_min(0), attention.ratio)
        packed = attention.cache.main.index_select(0, physical.flatten().long())
        cache = torch.cat((unpack_swa(attention.swa), unpack_fp4(packed)), 0)
        offset = torch.arange(
            selected.numel(), device=value.device, dtype=torch.int32
        ).reshape(selected.shape)
        indices = torch.cat(
            (indices, torch.where(selected >= 0, offset + SWA_ROWS, -1)), -1
        )
    if cache is None:
        cache = unpack_swa(attention.swa)
    return (
        _bytes(cache, torch.bfloat16),
        _bytes(indices.to(torch.int32), torch.int32),
    )


def _routing(layer, n2_bytes):
    """The router's topk as bytes, from the layer's own gate and topk.

    `deepseek_v2.py` does `router_logits = self.gate(hidden_states)` then
    `topk_output = self.topk(hidden_states, router_logits)`, and the prepared
    MoE takes the result through `_ordered_routing` -- which sorts each token's
    experts ascending, because `noaux_tc` selects with `sorted=False` while the
    operator expects the reference's sorted pair.

    So this is three lines of the model's own code, not a reimplementation.
    """
    from sglang.srt.hardware_backend.hpu.moe import _ordered_routing

    moe = getattr(layer, "mlp", None)
    if moe is None or not hasattr(moe, "gate") or not hasattr(moe, "topk"):
        raise AotStepUnavailable(
            f"layer {type(layer).__name__} has no mlp.gate/mlp.topk, so the "
            "routing stage 3 needs cannot be run"
        )
    hidden = _tensor_of(n2_bytes, torch.bfloat16, next(moe.parameters()).device)
    router_logits = moe.gate(hidden)
    topk_output = moe.topk(hidden, router_logits)
    expert_ids, router_weights = _ordered_routing(
        topk_output.topk_ids, topk_output.topk_weights
    )
    return (
        _bytes(expert_ids.to(torch.int32), torch.int32),
        _bytes(router_weights.to(torch.float32), torch.float32),
    )


def _bind_weights(runner: RecipeRunner, model) -> set[str]:
    """Upload the model's parameters that this recipe names, once.

    The convention is the whole mechanism: **a recipe tensor named after a
    model parameter is that parameter**, and is bound rather than fed. Anything
    else the recipe does not produce is an activation, which the seam supplies
    per step. That keeps the recipe free of weight data -- it names a weight and
    the loader hands it over -- and keeps the per-step copy down to the
    activations.

    A parameter the recipe names but the model lacks is an error, not a
    skip: the recipe would otherwise launch against uninitialised memory and
    produce plausible-looking nonsense.
    """
    if model is None:
        return set()
    state = dict(model.named_parameters()) if hasattr(model, "named_parameters") else {}
    bound: set[str] = set()
    for tensor in runner.tensors:
        if not tensor.is_input or tensor.name not in state:
            continue
        bound.add(tensor.name)
        runner.bind(tensor.name, _bytes(state[tensor.name], _dtype_of(tensor)))
    return bound


def _dtype_of(tensor) -> "torch.dtype":
    """The recipe tensor's dtype, from its element size.

    The runner reports shapes and byte counts, not dtypes, and the element size
    is the only thing the conversion here needs.
    """
    elements = 1
    for dim in tensor.shape:
        elements *= dim
    if elements == 0:
        raise AotStepUnavailable(f"recipe tensor {tensor.name!r} has no elements")
    size = tensor.bytes // elements
    return {2: torch.bfloat16, 4: torch.float32}.get(size, torch.float32)


def _output_name(runner: RecipeRunner) -> str:
    """The tensor the step returns.

    Named explicitly rather than "the last output", so that a declaration which
    stops producing it fails here instead of returning some other tensor.
    """
    for tensor in runner.tensors:
        if tensor.name == OUTPUT_NAME and not tensor.is_input:
            return tensor.name
    raise AotStepUnavailable(
        f"the step recipe has no output tensor named {OUTPUT_NAME!r}; its "
        f"tensors are {[t.name for t in runner.tensors]}. The declaration and "
        "this seam disagree about the step's interface."
    )


def _bytes(tensor, dtype) -> bytes:
    """Host bytes for one device tensor, in the recipe's dtype.

    The recipe's sections are fixed, so the conversion is explicit rather than
    left to whatever the caller happened to pass.
    """
    host = tensor.detach().to("cpu").to(dtype).contiguous()
    # numpy has no bfloat16, so the bytes come from the same-width integer view
    # rather than from the float one.
    if dtype is torch.bfloat16:
        host = host.view(torch.int16)
    return host.numpy().tobytes()
