"""TP2 all-reduce through 1Cat's native bridge (``tp2_fused_ar_norm_bridge.so``).

1Cat reduces each two-rank all-reduce by a direct HCL peer exchange on the
current stream plus one BF16 add, with no ``c10d`` work object and no
host-blocking wait.  With ``SGLANG_HPU_TP2_BRIDGE`` naming the bridge, the TP
communicator does the same for tensors within HCL's direct exchange limit;
anything larger keeps HCCL.

The reduction is one *mutating* op, the shape of the in-place collective it
replaces, so Dynamo functionalizes it the same way.  A functional exchange
plus a traced add was tried first and is wrong inside the compiled decode:
hpu_backend's partitions around an opaque op that reads an aliased partial
went NaN, or failed Synapse compile with "a cycle was found"
(SERVING_PERFORMANCE.md 389).

The bridge is linked against 1Cat's ``libSynapse.so`` + ``libhcl.so`` pair and
needs its HCL environment (see 1Cat's systemd unit), and sglang needs
``SGLANG_HPU_CAT_AS_SLICE_WRITES`` on that Synapse (SERVING_PERFORMANCE.md 387).
"""

from __future__ import annotations

import importlib.util
import logging
import os
import sys
from typing import Optional

import torch
import torch.distributed as dist

logger = logging.getLogger(__name__)

_BRIDGE_MODULE = "tp2_fused_ar_norm_bridge"

_bridge = None
_backend = None
_group: Optional[dist.ProcessGroup] = None
_max_count = 0


@torch.library.custom_op("sglang_hpu::tp2_all_reduce_", mutates_args=("x",))
def _tp2_all_reduce_(x: torch.Tensor) -> None:
    peer = torch.empty_like(x)
    _bridge.tp2_exchange_peer_current_stream(_backend, x, peer)
    x.add_(peer)


@_tp2_all_reduce_.register_fake
def _(x: torch.Tensor) -> None:
    return None


# Prepared plans exchange rather than all-reduce (the archived tp2_prepared.py lowered each
# reduction to this plus an add); eagerly it is only the plan's warm call.
@torch.library.custom_op("sglang_hpu::tp2_exchange_peer", mutates_args=())
def _tp2_exchange_peer(partial: torch.Tensor) -> torch.Tensor:
    peer = torch.empty_like(partial)
    return _bridge.tp2_exchange_peer_current_stream(_backend, partial, peer)


@_tp2_exchange_peer.register_fake
def _(partial: torch.Tensor) -> torch.Tensor:
    return torch.empty_like(partial)


def _load_bridge(path: str):
    loaded = sys.modules.get(_BRIDGE_MODULE)
    if loaded is not None:
        return loaded
    spec = importlib.util.spec_from_file_location(_BRIDGE_MODULE, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot load the TP2 bridge from {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def maybe_init_tp2_bridge(group: dist.ProcessGroup) -> None:
    """Bind the bridge to ``group`` (the TP device group) when the switch names one."""
    global _bridge, _backend, _group, _max_count
    from sglang.srt.environ import envs

    path = envs.SGLANG_HPU_TP2_BRIDGE.get()
    if not path or _group is not None:
        return
    if dist.get_world_size(group) != 2:
        if envs.SGLANG_HPU_DSV41_DEVICE_ENGRAM.get():
            # The library serves the device engram's producer here (``bind_device_engram_backend``), not a TP2 reduce.
            logger.info("TP2 bridge not bound: a %d-rank TP group; the library serves the device engram",
                        dist.get_world_size(group))
            return
        raise RuntimeError("SGLANG_HPU_TP2_BRIDGE requires a two-rank TP group")
    if not os.path.isfile(path):
        raise RuntimeError(f"SGLANG_HPU_TP2_BRIDGE does not exist: {path}")
    # The bridge binary reads its exchange mode from 1Cat's variable.
    if os.environ.get("VLLM_HPU_TP2_FUSED_AR_NORM_DIRECT_ALGORITHM") != "tp2-exchange":
        raise RuntimeError(
            "SGLANG_HPU_TP2_BRIDGE needs VLLM_HPU_TP2_FUSED_AR_NORM_DIRECT_ALGORITHM=tp2-exchange"
        )
    # The bridge asks ProcessGroupEagerHCCL for its communicator, which exists
    # only after a first collective.
    probe = torch.ones(128, dtype=torch.bfloat16, device="hpu")
    dist.all_reduce(probe, group=group)
    torch.hpu.synchronize()
    if not torch.equal(probe.cpu(), torch.full((128,), 2, dtype=torch.bfloat16)):
        raise RuntimeError("TP2 HCCL probe all-reduce failed")
    bridge = _load_bridge(path)
    bridge.set_use_tensor_ids(False)
    backend = group._get_backend(torch.device("hpu"))
    bridge.communicator_id(backend)
    _bridge, _backend, _group = bridge, backend, group
    _max_count = int(os.environ.get("HCL_TP2_DIRECT_MAX_COUNT", "163840"))
    logger.info("TP2 all-reduce via the native peer exchange (max %d elements)", _max_count)


def bind_device_engram_backend(group: dist.ProcessGroup) -> None:
    """Load the bridge for its ``DeviceEngramProducer`` on a TP group of any size, a single card included.

    The producer launches from the HCCL communicator's device context and needs no peer, so this binds the group's
    backend without routing any all-reduce through the bridge (``_group`` stays the TP2 binding's).
    """
    global _bridge, _backend
    from sglang.srt.environ import envs

    if _backend is not None:
        return
    path = envs.SGLANG_HPU_TP2_BRIDGE.get()
    if not path or not os.path.isfile(path):
        raise RuntimeError(f"device engram needs SGLANG_HPU_TP2_BRIDGE to name the bridge library, got {path!r}")
    # ProcessGroupEagerHCCL creates its communicator on the first collective.
    probe = torch.ones(128, dtype=torch.bfloat16, device="hpu")
    dist.all_reduce(probe, group=group)
    torch.hpu.synchronize()
    bridge = _load_bridge(path)
    bridge.set_use_tensor_ids(False)
    backend = group._get_backend(torch.device("hpu"))
    bridge.communicator_id(backend)
    _bridge, _backend = bridge, backend
    logger.info("device engram: bridge bound to a %d-rank group", dist.get_world_size(group))


def bound_to(group: dist.ProcessGroup) -> bool:
    return _group is not None and group is _group


def all_reduce(x: torch.Tensor) -> Optional[torch.Tensor]:
    """Reduce ``x`` in place by peer exchange, or return ``None`` to keep HCCL."""
    if x.dtype != torch.bfloat16 or x.numel() > _max_count or not x.is_contiguous():
        return None
    torch.ops.sglang_hpu.tp2_all_reduce_(x)
    return x
