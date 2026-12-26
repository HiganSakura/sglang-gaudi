# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# Adapted from https://github.com/vllm-project/vllm/blob/v0.6.4.post1/vllm/distributed/device_communicators/hpu_communicator.py

import torch
import torch.distributed as dist
from torch.distributed import ProcessGroup

from sglang.srt.distributed.utils import all_gather_single
from sglang.srt.environ import envs
from sglang.srt.utils import is_hpu

if is_hpu():
    import habana_frameworks.torch as htorch  # noqa: F401

# Read once: a per-collective env lookup would run eighty times a decode step.
_ALL_REDUCE_CONTIGUOUS = envs.SGLANG_HPU_ALL_REDUCE_CONTIGUOUS.get()
_ALL_REDUCE_NOWAIT = envs.SGLANG_HPU_ALL_REDUCE_NOWAIT.get()


@torch._dynamo.disable
def _outside_graph(collective, *args):
    """Runs ``collective`` between two compiled graphs: a step program over several cards is cut at its collectives,
    because the HPU compiler partitions one graph holding all of them for over an hour (SERVING_PERFORMANCE.md), and
    the pieces and the collectives between them are what the Rust step replay records."""
    return collective(*args)


class HpuCommunicator:
    """Collectives that stay inside the lazy frontend's graph.

    This class used to call ``htorch.core.mark_step()`` before every collective,
    under a FIXME from vLLM saying it worked around a bridge bug that occurs when
    ``PT_HPU_ENABLE_LAZY_COLLECTIVES=true`` - "which is required for tensor
    parallel HPUGraph inference", i.e. exactly the configuration this deployment
    requires.  Gating those flushes changed nothing (``dsv4/STEP_LATENCY_NOTES.md``
    6.51, 6.53), so they are gone rather than conditional: with lazy collectives
    owning the collective, a collective is a node in the graph and a manual flush
    is a boundary the frontend did not ask for.  The environment no longer holds
    two behaviours to choose between, so this file does not branch on it.

    ``import habana_frameworks.torch`` stays because ``all_gather_single``
    dispatches through it.
    """

    def __init__(self, group: ProcessGroup, is_tp: bool = False):
        if not is_hpu():
            self.disabled = True
            return
        self.disabled = False
        self.group = group
        self.world_size = dist.get_world_size(self.group)
        self.use_tp2_bridge = False
        if is_tp:
            from sglang.srt.hardware_backend.hpu import hpu_bridge

            hpu_bridge.maybe_init_tp2_bridge(self.group)
            self.use_tp2_bridge = hpu_bridge.bound_to(self.group)

    def all_reduce(self, x: torch.Tensor) -> torch.Tensor:
        if torch.compiler.is_compiling():
            return _outside_graph(self._all_reduce, x)
        return self._all_reduce(x)

    def _all_reduce(self, x: torch.Tensor) -> torch.Tensor:
        # An in-place lazy collective on a *view* makes the bridge emit a
        # StepMarker first, so the strided insert after the collective sees the
        # updated tensor (habana_lazy/view_utils.cpp:731, whose own TODO says
        # this is unnecessary for a contiguous view). Under graph capture every
        # such marker ends a SingleHPUGraph, and the captured decode graph is
        # replayed as a sequence of those at ~209 us each
        # (STEP_LATENCY_NOTES.md 6.336, 6.337).
        #
        # Reducing a contiguous copy instead leaves the collective's tensor
        # with no stride params, so the marker does not fire. The copy back is
        # a strided insert, which is what the marker existed to order -- but it
        # happens after the collective rather than forcing a flush before it.
        # ``clone``, and not gated on ``is_contiguous``. The bridge's test is
        # whether the tensor carries *stride params* that are unevaluated, not
        # whether PyTorch calls it contiguous, and a tensor from squeeze /
        # slice / flatten is contiguous while still being a lazy view -- the
        # boundary tails in 6.337 are literally
        # ``aten::squeeze(aten::slice, prim::Constant)``. Gating on
        # ``not x.is_contiguous()`` therefore skipped every tensor that
        # mattered and left the sub-graph count at 163.
        if self.use_tp2_bridge:
            from sglang.srt.hardware_backend.hpu import hpu_bridge

            reduced = hpu_bridge.all_reduce(x)
            if reduced is not None:
                return reduced
        if _ALL_REDUCE_CONTIGUOUS:
            buf = x.clone()
            dist.all_reduce(buf, group=self.group)
            x.copy_(buf)
            return x
        if _ALL_REDUCE_NOWAIT:
            # A synchronous all_reduce ends in Work::wait(), and
            # ProcessGroupLazyHCCL::WorkLazy::wait emits a StepMarker - which
            # under capture ends a SingleHPUGraph. That is the second marker
            # each collective costs, after the views one above, and the
            # expensive half: ~314 us against ~99 us (6.338).
            #
            # With PT_HPU_ENABLE_LAZY_COLLECTIVES=1 the collective is a node in
            # the lazy graph, so the graph already orders it against its
            # consumer and the wait is what forces a flush rather than what
            # establishes correctness. The handle is dropped deliberately.
            dist.all_reduce(x, group=self.group, async_op=True)
            return x
        dist.all_reduce(x, group=self.group)
        return x

    def all_gather(self, x: torch.Tensor, dim: int = -1) -> torch.Tensor:
        if torch.compiler.is_compiling():
            return _outside_graph(self._all_gather, x, dim)
        return self._all_gather(x, dim)

    def _all_gather(self, x: torch.Tensor, dim: int = -1) -> torch.Tensor:
        world_size = self.world_size
        if dim < 0:
            # Convert negative dim to positive.
            dim += x.dim()
        input_size = x.size()
        # ``zeros``, not ``empty``: the gather writes into this tensor, which makes
        # it the *destination* of a device-to-device copy, and the lazy frontend
        # attaches ``hpu::control_edge_`` to such a destination and passes it as
        # the copy's second input
        # (``habana_kernels/lazy_kernels.cpp:92-99``).  ``ValidateSyncInputTensors``
        # then rejects the launch if that input has no storage
        # (``hpu_lazy_tensors.cpp:857``) - and in this frontend ``torch.empty``
        # returns a ``Data`` whose storage is materialised later, so an ``empty``
        # destination is exactly the input with no storage that the failure names
        # (``dsv4/STEP_LATENCY_NOTES.md`` 6.55-6.56).  ``zeros`` materialises it.
        output_tensor = torch.zeros(
            (world_size,) + input_size, dtype=x.dtype, device=x.device
        )
        all_gather_single(output_tensor, x, group=self.group)
        # Reshape
        output_tensor = output_tensor.movedim(0, dim)
        output_tensor = output_tensor.reshape(
            input_size[:dim] + (world_size * input_size[dim],) + input_size[dim + 1 :]
        )
        return output_tensor
