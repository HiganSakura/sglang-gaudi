"""Gaudi/HPU runtime contract, environment defaults, and capability reporting.

This module owns the one supported DeepSeek-V4.1 Gaudi serving contract used
by SGLang:

* tensor parallel size 8 across the eight Gaudi2 cards;
* no pipeline parallelism and no context parallelism (both size 1);
* greedy single-request (C1) prefill and decode.

Keeping the contract in one place lets the argument-resolution hooks, the
attention dispatch, and the launcher agree on exactly what is validated, and
lets an operator print a machine-readable report of what the running host can
actually do.
"""

# The arrangement is plain TP8, and it is NOT optimised.  8 cards at TP8 with no
# pipeline parallelism, no context parallelism and one request at a time is the
# layout that was made to work, not one that was tuned.  Treat every absent
# feature as an open optimisation rather than a considered choice, and expect the
# throughput and latency numbers to say so.
#
# TP8 needs eight visible cards: ``torch.hpu`` enumerates only what
# ``HABANA_VISIBLE_MODULES`` exposes, so an inherited four-card value presents
# half the machine and ``require_visible_devices`` below refuses the launch.

from __future__ import annotations

import logging
import platform as _platform
from typing import Optional

import msgspec

from sglang.srt.hardware_backend.hpu import flashinfer_gaudi as _flashinfer_gaudi
from sglang.srt.hardware_backend.hpu.flashinfer_gaudi import (
    FlashInferGaudiCapabilities,
)
from sglang.srt.platforms.hpu import hpu_is_available

logger = logging.getLogger(__name__)

GAUDI_V41_TP_SIZE = 8
#: The archived sharded layouts.  The served path is DP-X - one card a process, tp 1 - so these are what the launcher
#: and the model hook both refuse, with a message that points at the archive.
GAUDI_V41_SUPPORTED_TP_SIZES = (4, 8)
#: The most independent replicas a host can run: one card each.
GAUDI_V41_MAX_DP_SIZE = 8


class GaudiV41Contract(msgspec.Struct, frozen=True):
    """The supported DeepSeek-V4.1 Gaudi serving profile: plain TP8."""

    tp_size: int = GAUDI_V41_TP_SIZE


GAUDI_V41_CONTRACT = GaudiV41Contract()


def require_visible_devices(tp_size: int = GAUDI_V41_TP_SIZE) -> None:
    """Refuse to launch TP8 on a host that does not expose eight cards.

    ``torch.hpu`` enumerates only what ``HABANA_VISIBLE_MODULES`` exposes.  A
    four-card value inherited from a vLLM-style unit makes half the machine
    invisible, and every downstream check still compares against the contract, so
    the run would be configured for eight ranks over four devices rather than
    refused.  Checked here, before the model is loaded, because the failure
    otherwise surfaces as a collective or an out-of-range device index much later
    and reads like a kernel problem.
    """
    if not hpu_is_available():
        return
    import torch

    try:
        visible = int(torch.hpu.device_count())
    except Exception:  # pragma: no cover - the bridge is optional here
        return
    if visible and visible < tp_size:
        raise ValueError(
            f"DeepSeek-V4.1 Gaudi requires tensor parallel size {tp_size}, but "
            f"only {visible} HPU device(s) are visible to torch.hpu. "
            "HABANA_VISIBLE_MODULES is probably set to a smaller set -- a "
            "four-card value such as '0,1,2,3' exposes half the host. Set it to "
            "all eight devices or leave it unset to use every device."
        )


# The environment this deployment pins, and which of it is a *choice*.
#
# Most of what used to live here was a knob with one good answer, and a knob
# with one good answer is not a knob - it is a way to get the deployment wrong
# from a parent process.  So each entry below is either a measured constant,
# which the launcher overrides and complains about if it had to, or a genuine
# default that an operator may change.
#
# Deleted rather than defaulted: ``PT_HPU_EAGER_PIPELINE_ENABLE``,
# ``PT_HPU_EAGER_COLLECTIVE_PIPELINE_ENABLE`` and ``PT_HPU_ENABLE_EAGER_CACHE``.
# They configure the eager frontend's pipelining, and under the lazy frontend -
# which is now the only frontend - there is no such thing to configure.  They
# were also the one difference between these runs and a stock lazy deployment,
# which is worth not carrying.
#
# ``HABANA_VISIBLE_MODULES`` and ``HLS_MODULE_ID`` are not here either: they are
# host-specific and belong to the launch environment, not to SGLang.
GAUDI_RUNTIME_ENVIRONMENT_REQUIRED: dict[str, str] = {
    # The bridge's accumulation thread pool is what defers work, and a deferred op
    # leaves its output without storage until the pool runs it - which the next
    # launch then rejects.  AccThread::IsAccThreadEnabled is
    # PT_HPU_LAZY_ACC_PAR_MODE != 0 && PT_HPU_LAZY_MODE == 1
    # (habana_helpers/kernels_accumulation.cpp:113), so disabling it removes the
    # whole class: with it set, ValidateSyncInputTensors and Empty tensor optional
    # are both zero, the served path answers correctly, and the measured decode
    # step is 142.5 ms against the eager baseline's 518 (6.36 vs 6.82).
    "PT_HPU_LAZY_ACC_PAR_MODE": "0",
    # The lazy frontend is the only one.  The eager frontend is gone: the HPU
    # graph replay needs ``HPUGraph``, which raises outside lazy mode
    # (``graphs.py:51``), and the eager Dynamo backend cannot run under the lazy
    # frontend anyway (``STEP_LATENCY_NOTES.md`` 6.39).
    "PT_HPU_LAZY_MODE": "1",
    # Measured: with this at 0 every lazy boot died in an attention all-reduce
    # (``ValidateSyncInputTensors``, 6.40/6.41); with it at 1 the collective
    # completes and the boot moves on (6.42).  One value works and the other
    # does not, so the choice is not offered.
    "PT_HPU_ENABLE_LAZY_COLLECTIVES": "1",
    # Pinned again, having been removed on the reasoning that the frontend should
    # choose instead of a process-wide switch (6.44).  The frontend does choose -
    # ``get_compiler_backend()`` answers "eager" - but "eager" is a *backend*, so
    # Dynamo still builds and guards a graph around the decorated body.  With the
    # lazy frontend owning the graph, the plain body is what we want and Dynamo
    # should not be in the path at all; ``lazy.dynamo_tracing`` still lifts this
    # for the captures that want compilation, and those are unreachable here.
    "TORCH_COMPILE_DISABLE": "1",
}

GAUDI_RUNTIME_ENVIRONMENT_DEFAULTS: dict[str, str] = {
    "PT_HPU_WEIGHT_SHARING": "0",
    # Leave headroom in the global HBM pool for compiled recipe programs.
    "PT_HPU_POOL_MEM_ACQUIRE_PERC": "95",
    "RUNTIME_SCALE_PATCHING": "0",
    "TORCH_DEVICE_BACKEND_AUTOLOAD": "0",
    # ``TORCH_COMPILE_DISABLE=1`` was pinned here to make the *eager* body the
    # process-wide default, and the capture machinery lifted it around every
    # compiled call it wanted live (``lazy.dynamo_tracing``).  It is not pinned
    # now because the frontend chooses instead: ``get_compiler_backend()``
    # returns "eager" under the lazy frontend, so a decorated helper runs its
    # plain body there without a process-wide switch (6.39).
    "OMP_NUM_THREADS": "1",
    # HCCL: let the collective library choose the primitive.
    "HCCL_PRIM_COLLECTIVE_MASK": "0",
}


def runtime_environment_defaults() -> dict[str, str]:
    """Return a copy of the Gaudi runtime environment defaults."""
    return dict(GAUDI_RUNTIME_ENVIRONMENT_DEFAULTS)


def runtime_environment_required() -> dict[str, str]:
    """Return a copy of the Gaudi runtime values that are not optional.

    Applied by the launcher as an override rather than a default, because these
    are the values this deployment has been measured to require rather than
    preferences.  See the note above the table.
    """
    return dict(GAUDI_RUNTIME_ENVIRONMENT_REQUIRED)


class GaudiCapabilityReport(msgspec.Struct, frozen=True):
    """Machine-readable summary of Gaudi availability on the current host."""

    torch_version: str
    python_version: str
    machine: str
    hpu_available: bool
    hpu_device_count: int
    hpu_device_name: Optional[str]
    flashinfer_gaudi_available: bool
    flashinfer_gaudi: FlashInferGaudiCapabilities
    contract: GaudiV41Contract = msgspec.field(default_factory=GaudiV41Contract)
    exclusions: tuple[str, ...] = (
        "pipeline parallelism (PP>1)",
        "speculative decoding (DSpark/DFlash)",
        "multi-request batching beyond C1",
        "graph replay",
    )

    def as_dict(self) -> dict:
        return {
            "torch_version": self.torch_version,
            "python_version": self.python_version,
            "machine": self.machine,
            "hpu_available": self.hpu_available,
            "hpu_device_count": self.hpu_device_count,
            "hpu_device_name": self.hpu_device_name,
            "flashinfer_gaudi_available": self.flashinfer_gaudi_available,
            "flashinfer_gaudi": {
                "mla_prefill": self.flashinfer_gaudi.mla_prefill,
                "mla_decode": self.flashinfer_gaudi.mla_decode,
                "paged_kv": self.flashinfer_gaudi.paged_kv,
                "fp8": self.flashinfer_gaudi.fp8,
            },
            "contract": {
                "tp_size": self.contract.tp_size,
            },
            "exclusions": list(self.exclusions),
        }


def build_capability_report() -> GaudiCapabilityReport:
    """Probe the host and return a Gaudi capability report.

    The report never imports Habana kernels; it only imports the PyTorch
    bridge when it is installed (through ``hpu_is_available``), so it is safe
    to call from CPU-only CI.
    """
    import torch

    hpu_available = hpu_is_available()
    hpu_device_count = 0
    hpu_device_name: Optional[str] = None
    if hpu_available:
        try:
            hpu_device_count = int(torch.hpu.device_count())
            if hpu_device_count:
                hpu_device_name = str(torch.hpu.get_device_name(0))
        except Exception:
            hpu_device_count = 0
            hpu_device_name = None

    return GaudiCapabilityReport(
        torch_version=str(torch.__version__),
        python_version=_platform.python_version(),
        machine=_platform.machine(),
        hpu_available=hpu_available,
        hpu_device_count=hpu_device_count,
        hpu_device_name=hpu_device_name,
        flashinfer_gaudi_available=_flashinfer_gaudi.is_available(),
        flashinfer_gaudi=_flashinfer_gaudi.capabilities(),
    )
