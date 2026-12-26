"""Portable replacement for 1Cat's native TP2/PP communication bridge.

1Cat's ``vllm_gaudi/distributed/tp2_fused_ar_norm.py`` registers its collective ops with
``torch.library`` in **Python** and delegates to a native extension accessed through
``torch._vllm_gaudi_tp2_fused_ar_norm_runtime[0]``.  That extension
(``tp2_fused_ar_norm_bridge.so``) talks to ``libhcl.so`` and to a **patched**
``habana::CollectiveOperator``, and its own README is explicit about the consequence:

    This patch changes the ``CollectiveOperator`` virtual interface.  A successful import
    or an available ``torch.ops.hccl`` schema is not proof of ABI compatibility.  Using a
    different backend can omit native execution and return uninitialized outputs.

So the native extension is not portable across backends.  **What is portable is the
contract**: nine bridge methods whose *semantics* are collective communication, not
kernel arithmetic.  This module implements them with ``torch.distributed``, which is
slower than HCL's fused path but correct — and correctness is what unblocks the Python.

The two exchange primitives are the important part.  ``tp2_exchange_peer`` and
``pp_exchange_peer`` **swap buffers between a pair of ranks**: rank *a* sends its partial
and receives its peer's, simultaneously.  That is not an all-reduce and not a broadcast —
it is a pairwise exchange, so it is implemented as concurrent ``isend``/``irecv`` through
``batch_isend_irecv``.  Doing it with two blocking calls in a fixed order deadlocks when
the ranks disagree about order; posting both directions before waiting does not.

``allreduce_residual_rms_norm`` is a genuine fused computation, but a *decomposable* one:
all-reduce the partial, add the residual, RMS-normalize with the given epsilon, and emit
the three outputs plus the inverse RMS.  Composing it from separate ops changes the launch
count, never the result — which is why the bridge also reports ``collective_launch_count``,
so a caller can see that it is on the composed path rather than believing it is fused.
"""

from __future__ import annotations

import torch
import torch.distributed as dist

__all__ = ["DistributedBridge", "attach_bridge", "get_bridge", "RUNTIME_ATTR"]


RUNTIME_ATTR = "_vllm_gaudi_tp2_fused_ar_norm_runtime"


def _group_rank(group) -> int:
    """This process's rank within ``group``, or 0 when there is no group to be ranked in."""
    if group is None or not dist.is_available() or not dist.is_initialized():
        return 0
    return dist.get_rank(group)


class DistributedBridge:
    """The nine methods 1Cat's fused-boundary Python expects, over torch.distributed.

    ``tp_group``/``pp_group`` are process groups of exactly two ranks each, or ``None``
    to run single-rank (where every exchange is the identity and every all-reduce is a
    no-op).  Single-rank operation matters: it lets the ported Python be exercised on one
    card without a distributed launch.
    """

    def __init__(self, *, tp_group=None, pp_group=None, tp_rank=None, pp_rank=None, device=None):
        self.tp_group = tp_group
        self.pp_group = pp_group
        # Derive the ranks from the groups rather than defaulting them to zero.  Both defaulted
        # to 0 previously, and `attach_bridge()` passes no arguments, so on every process
        # `communicator_id()` returned 0 — meaning every rank pair presented the same identity
        # to anything keying prepared communication on it.  An explicit argument still wins.
        self.tp_rank = tp_rank if tp_rank is not None else _group_rank(tp_group)
        self.pp_rank = pp_rank if pp_rank is not None else _group_rank(pp_group)
        self.device = device
        self._launches = 0
        self._prepared = False
        self._use_tensor_ids = False

    # -- introspection -----------------------------------------------------

    def collective_launch_count(self) -> int:
        return self._launches

    def communicator_id(self) -> int:
        """A stable id for this rank pair, used to key prepared communication."""
        return (self.pp_rank << 8) | self.tp_rank

    def native_decode_graph_available(self) -> bool:
        """Always false: this bridge has no captured native decode graph."""
        return False

    def set_prepared_communication(self, enabled: bool) -> None:
        """1Cat can prepare communication ahead of use; this bridge cannot.

        The flag was previously stored and **never read** — a caller asking for prepared
        communication got no preparation and no indication.  Refusing is the honest answer:
        silently accepting a behavioural request is the same defect as a `_has` guard that
        returns its input, and it is worse here because the caller has explicitly asked for a
        different execution strategy.
        """
        if enabled:
            raise NotImplementedError(
                "prepared communication is not implemented; this bridge issues its collectives "
                "directly and cannot pre-arrange them"
            )
        self._prepared = False

    def set_use_tensor_ids(self, enabled: bool) -> None:
        """Tensor-id addressed communication is not implemented either.

        Same reasoning as above: the flag was written and never read, so enabling it changed
        nothing while appearing to select a transport.
        """
        if enabled:
            raise NotImplementedError(
                "tensor-id communication is not implemented; this bridge addresses peers by rank"
            )
        self._use_tensor_ids = False

    # -- collectives -------------------------------------------------------

    def _exit_group(self, group):
        return group is None or dist.get_world_size(group) < 2

    def _peer_rank(self, group) -> int:
        """The other member of a two-rank group, by GLOBAL rank.

        ``dist.get_rank(group)`` returns the process's **global** rank, not its index within the
        group, so ``1 - get_rank(group)`` is only the peer when the group happens to be ranks
        ``{0, 1}``.  For a TP pair of ranks ``{4, 5}`` it returns ``-3`` and ``-4``.  The group's
        membership has to be looked up to map one to the other.
        """
        if self._exit_group(group):
            raise ValueError("peer exchange needs a group of at least two ranks")
        if dist.get_world_size(group) != 2:
            raise ValueError(
                f"peer exchange expects a two-rank group, got {dist.get_world_size(group)}"
            )
        ranks = list(dist.get_process_group_ranks(group))
        return ranks[1 - ranks.index(dist.get_rank(group))]

    def _exchange(self, group, partial: torch.Tensor, peer: torch.Tensor) -> torch.Tensor:
        """Simultaneously send ``partial`` and receive into ``peer``."""
        if self._exit_group(group):
            peer.copy_(partial)
            self._launches += 1
            return peer
        dst = self._peer_rank(group)
        # Post both directions before waiting: a send-then-receive order deadlocks when
        # the two ranks disagree, and batch_isend_irecv is what makes it an exchange
        # rather than two ordered transfers.
        ops = [
            dist.P2POp(dist.isend, partial.contiguous(), dst, group),
            dist.P2POp(dist.irecv, peer, dst, group),
        ]
        for work in dist.batch_isend_irecv(ops):
            work.wait()
        self._launches += 1
        return peer

    def tp2_exchange_peer_current_stream(self, backend, partial: torch.Tensor, peer: torch.Tensor):
        """Exchange the partial with the paired TP rank, writing into ``peer``."""
        return self._exchange(self.tp_group, partial, peer)

    def pp_exchange_peer_current_stream(self, backend, partial: torch.Tensor, peer: torch.Tensor):
        """Exchange the partial with the paired PP rank, writing into ``peer``."""
        return self._exchange(self.pp_group, partial, peer)

    def tp2_allreduce_plain_current_stream(self, backend, partial: torch.Tensor, reduced: torch.Tensor):
        """Sum across the TP group into ``reduced``; the identity on a single rank."""
        if self._exit_group(self.tp_group):
            reduced.copy_(partial)
        else:
            # all_reduce is in place, and `partial` belongs to the caller: the op that reaches
            # here advertises a fresh output and must not consume its input.  Reducing a clone
            # rather than `partial` is the difference between a functional op and one that
            # silently corrupts the caller's tensor.
            reduced.copy_(partial)
            dist.all_reduce(reduced, group=self.tp_group)
        self._launches += 1
        return reduced

    def allreduce_residual_rms_norm_current_stream(
        self,
        backend,
        partial: torch.Tensor,
        residual: torch.Tensor,
        weight: torch.Tensor,
        reduced: torch.Tensor,
        normalized: torch.Tensor,
        residual_out: torch.Tensor,
        inverse_rms: torch.Tensor,
        epsilon: float,
    ):
        """All-reduce, add the residual, then RMS-normalize — decomposed, not fused.

        1Cat runs this as a single HCL collective with an attached normalization.  Here it
        is three ops, so ``collective_launch_count`` reports the composed path and a caller
        cannot mistake it for the fused one.  The arithmetic is the same computation, in
        FP32 for the reduction and the reciprocal RMS, and back to the input dtype for the
        normalized output.
        """
        if self._exit_group(self.tp_group):
            summed = partial
        else:
            summed = partial.clone()
            dist.all_reduce(summed, group=self.tp_group)
        reduced.copy_(summed)
        combined = summed.float() + residual.float()
        residual_out.copy_(combined.to(residual.dtype))
        # RMS over the last dimension, matching the fused kernel's contract.
        variance = combined.pow(2).mean(dim=-1, keepdim=True)
        rms = torch.rsqrt(variance + epsilon)
        inverse_rms.copy_(rms)
        # Narrow ONCE, after the weight multiply.  The previous form was
        # ``(combined * rms).to(dtype) * weight``, which narrows first and then scales in the
        # wider dtype - one rounding in the wrong place, and inconsistent with
        # ``_attention_norm``, which computes ``(x * scale * weight).to(dtype)``.  Two
        # implementations of the same normalisation disagreeing in the last bits is precisely
        # the kind of thing that shows up as a tolerance failure nobody can localise.
        normalized.copy_((combined * rms * weight.float()).to(normalized.dtype))
        self._launches += 3
        return residual_out, normalized


def attach_bridge(**kwargs) -> DistributedBridge:
    """Install a :class:`DistributedBridge` as 1Cat's runtime attribute.

    The ported Python resolves its runtime through ``getattr(torch, "_vllm_gaudi_tp2_...")``,
    so the attribute is installed under that exact name rather than imported — that is how
    the original is discovered, and mirroring it means the ported modules need no edits.
    """
    bridge = DistributedBridge(**kwargs)
    setattr(torch, RUNTIME_ATTR, (bridge, None, None))
    # Register the op shims as well as installing the bridge.  These were two separate steps and
    # nothing connected them: `register_dsv41_ops()` was called only from tests, so in production
    # none of the 105 ops existed, every `hasattr(torch.ops.custom_op, name)` returned False, and
    # each dispatch silently took its torch fallback.  Anything that attaches a bridge needs the
    # ops that bridge serves, so attaching does both.  The import is local because native_ops
    # imports this module.
    from sglang.srt.hardware_backend.hpu.dsv4 import native_ops

    native_ops.register_dsv41_ops()
    return bridge


def get_bridge() -> DistributedBridge:
    runtime = getattr(torch, RUNTIME_ATTR, None)
    if runtime is None:
        raise RuntimeError("TP2 fused all-reduce runtime is not initialized")
    return runtime[0]
