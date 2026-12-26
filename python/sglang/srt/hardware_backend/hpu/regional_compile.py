"""Compile the tensor-heavy parts of a model's decoder layers for Gaudi with ``torch.compile(backend="hpu_backend")``.

Eager HPU costs ~100 us an op, and a decode step is thousands of small ops (norms, projections, gating, residuals), so
running a layer eagerly is dispatch-bound by an order of magnitude: a 64-layer Qwen-shaped MLP stack measured 70.8 ms
eager against 4.9 ms compiled on one Gaudi2, the compiled one near its 3.5 ms weight-read floor.

The parts are a layer's mixer, MLP and norms; the layer's own forward (the communicator's per-layer reduction
decisions, built as Python callables) stays eager. Attention modules given as boundaries also stay eager inside a
compiled part: their backends plan in Python and run their own native kernels. Parts of one class share a code object
and, with ``inline_inbuilt_nn_modules``, one graph with the parameters as inputs.
"""

from __future__ import annotations

from typing import Iterable

import torch
import torch._dynamo.config as dynamo_config

# Graphs a code object may hold: shapes (batch sizes, prefill lengths) times the variants. Hitting the limit raises
# instead of quietly running the part eagerly.
_CACHE_SIZE = 512


def _configure_dynamo() -> None:
    dynamo_config.cache_size_limit = max(dynamo_config.cache_size_limit, _CACHE_SIZE)
    dynamo_config.accumulated_cache_size_limit = max(dynamo_config.accumulated_cache_size_limit, 8 * _CACHE_SIZE)
    dynamo_config.fail_on_recompile_limit_hit = True


def _compile(fn):
    # Static shapes, one graph a shape: after a second shape, automatic dynamic shapes would switch a part to a
    # dynamic-shape recipe, which on Gaudi runs far slower than the static one.
    return torch.compile(fn, backend="hpu_backend", dynamic=False)


def compiles() -> bool:
    """Whether this process compiles with ``torch.compile``: the eager frontend does; the lazy frontend instead runs
    whole decode steps as captured HPU graphs (``hardware_backend/hpu/graph_runner``)."""
    from habana_frameworks.torch.utils.internal import is_lazy

    return not is_lazy()


def compile_static(fn):
    """``fn`` (tensors and Python ints in, tensors out) compiled with static shapes, one graph a shape; ``fn`` itself
    under the lazy frontend, which records its own graphs."""
    if not compiles():
        return fn
    _configure_dynamo()
    return _compile(fn)


def compile_parts(
    layers: Iterable[tuple[torch.nn.Module, tuple[str, ...]]], *, boundaries: tuple[type, ...]
) -> None:
    """Replace each named part of each layer (a submodule, or a method of the layer) by its compiled version."""
    if not compiles():
        return
    _configure_dynamo()
    layers = list(layers)
    for layer, _ in layers:
        for module in layer.modules():
            if isinstance(module, boundaries):
                module.forward = torch.compiler.disable(module.forward)
    for layer, parts in layers:
        for name in parts:
            part = getattr(layer, name)
            if isinstance(part, torch.nn.Module):
                part.forward = _compile(part.forward)
            else:
                setattr(layer, name, _compile(part))
