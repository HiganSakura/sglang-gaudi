"""Intel Gaudi/HPU device operations for SRT."""

import logging
import os
from importlib.util import find_spec
from typing import Optional

import torch

from sglang.srt.platforms.device_mixin import (
    DeviceCapability,
    DeviceMixin,
    PlatformEnum,
)
from sglang.srt.platforms.interface import SRTPlatform

logger = logging.getLogger(__name__)


def _install_triton_gaudi_bridge_shim() -> None:
    """Supply the Triton launch ABI when the installed bridge does not have it.

    The Triton Gaudi backend calls four names on ``_hpu_C``
    (``_triton_gaudi_launch_abi``, ``_triton_gaudi_register_artifact``,
    ``_triton_gaudi_unregister_artifact``, ``_triton_gaudi_launch``) and fails
    closed if any is missing. Upstream has not shipped them yet, so the shim in
    ``hardware_backend/hpu/dsv4/triton_bridge_shim.py`` provides them; it never
    replaces a function the bridge already defines, so this becomes a no-op once
    the bridge carries the ABI itself.

    Must run before the bridge is first used for a launch, which is why it
    happens here rather than lazily on the Triton path.
    """
    try:
        from sglang.srt.hardware_backend.hpu.dsv4.triton_bridge_shim import install
    except ImportError:
        return
    try:
        install()
    except Exception as exc:  # pragma: no cover - the bridge is optional here
        # A missing or unusable bridge must not break a non-Triton HPU run.
        logger.warning("Triton Gaudi bridge shim was not installed: %s", exc)


def _register_hpu_device_backend() -> None:
    """Import the Habana bridge so ``torch.hpu`` is a registered device module.

    ``torch.get_device_module("hpu")`` (used by the distributed bootstrap and
    many layer helpers) only works once the bridge has been imported, and the
    supported Gaudi contract pins ``TORCH_DEVICE_BACKEND_AUTOLOAD=0``, so no
    import happens implicitly. The bridge import order is not something the
    rest of SRT can guarantee, so register it when the HPU platform is built.
    """
    if find_spec("habana_frameworks") is None:
        return
    # Before the bridge import: Synapse builds its kernel database while
    # habana_frameworks.torch is imported, reading GC_KERNEL_PATH once. The
    # DeepSeek-V4.1 native operators are only found if this build's kernel
    # library is already listed, and the failure otherwise shows up much later
    # as an opaque synStatus 26 graph-compile error.
    try:
        from sglang.srt.hardware_backend.hpu import native

        native.configure_kernel_database()
    except Exception as exc:  # pragma: no cover - optional on non-DSv4 hosts
        logger.debug("Gaudi kernel database not configured: %s", exc)
    # **The compiled decode path needs a recipe cache to be fast.** Synapse
    # compiles a recipe per traced region, which is what makes the capture
    # 0.49 s/token; with nowhere to keep them, the same kernels are rebuilt
    # every step and the step costs ~46 s while the device idles at 0% AIP.
    # Measured on gaudi-host: 2.0 tok/s with the cache, 0.022 tok/s without.
    #
    # ``setdefault`` so a deployment that points this somewhere durable, or at
    # a cache it already warmed, keeps its own value -- the reference launcher
    # uses ``$HOME/recipe_cache_eager``. ``delete=false`` so a restart reuses
    # what it compiled; the cost of a cold cache is one 53 s first request.
    os.environ.setdefault(
        "PT_HPU_RECIPE_CACHE_CONFIG",
        f"{os.path.expanduser('~/.cache/sglang/hpu_recipes')}/rank{{rank}},false,8192,false",
    )
    import habana_frameworks.torch  # noqa: F401
    _install_triton_gaudi_bridge_shim()


def expand_recipe_cache_rank(rank: int) -> None:
    """Give this process its own recipe cache, as 1Cat keeps one per rank (``<dir>/rank{rank}``).

    Synapse reads ``PT_HPU_RECIPE_CACHE_CONFIG`` when the device is acquired, and refuses ``{rank}`` in a path,
    so each worker expands it before any device call (1Cat's ``hpu_worker`` does the same).
    """
    config = os.environ.get("PT_HPU_RECIPE_CACHE_CONFIG", "")
    if "{rank}" in config:
        os.environ["PT_HPU_RECIPE_CACHE_CONFIG"] = config.replace("{rank}", str(rank))


def hpu_is_available() -> bool:
    """Whether a usable Gaudi/HPU device backend is present.

    ``torch.hpu`` only exists after the Habana bridge is imported, and the
    supported contract pins ``TORCH_DEVICE_BACKEND_AUTOLOAD=0``, so probe by
    importing the bridge first instead of depending on torch's autoload (which
    also makes the answer import-order independent, like official's
    ``find_spec`` check).

    Answered once and kept as a plain global: Dynamo cannot trace ``find_spec`` and ignores the ``lru_cache`` of callers such
    as ``is_hpu``, so a call inside a compiled step broke its graph at every layer and dropped whole frames to eager.
    """
    global _HPU_AVAILABLE
    if _HPU_AVAILABLE is None:
        _HPU_AVAILABLE = find_spec("habana_frameworks") is not None and _registered_and_available()
    return _HPU_AVAILABLE


_HPU_AVAILABLE: bool | None = None


def _registered_and_available() -> bool:
    _register_hpu_device_backend()
    return hasattr(torch, "hpu") and torch.hpu.is_available()


def cast_weight_for_hpu(weight: torch.Tensor) -> torch.Tensor:
    """Widen the weight dtypes the Gaudi bridge refuses to accept.

    ``float8_e8m0fnu`` (the checkpoint's block-scale dtype) makes the bridge's
    ``is_supported_type`` check fail before the tensor can reach the device, so
    a host-side e8m0 cannot even be copied into a device buffer. Every loader
    in the tree widens that scale to float32 anyway; doing it here keeps the
    e8m0 values off the device boundary. The cast is lossless — e8m0 holds
    powers of two, which float32 represents exactly — so any destination that
    really wants e8m0 gets the same bytes back.
    """
    if weight.dtype is torch.float8_e8m0fnu:
        return weight.float()
    return weight


class HPUDeviceMixin(DeviceMixin):
    """HPU implementation of the shared device operations."""

    _enum: PlatformEnum = PlatformEnum.HPU
    device_name: str = "hpu"
    device_type: str = "hpu"

    def __init__(self) -> None:
        _register_hpu_device_backend()

    def get_device_total_memory(self, device_id: int = 0) -> int:
        # The Habana bridge returns device properties as a repr string with no
        # ``total_memory`` attribute, so read the total from mem_get_info.
        return int(torch.hpu.mem_get_info(device_id)[1])

    def get_current_memory_usage(self, device: Optional[torch.device] = None) -> float:
        return float(torch.hpu.max_memory_allocated(device))

    def get_device(self, local_rank: int) -> torch.device:
        return torch.device("hpu", local_rank)

    def set_device(self, device: torch.device) -> None:
        torch.hpu.set_device(device)

    def get_device_name(self, device_id: int = 0) -> str:
        return str(torch.hpu.get_device_name(device_id))

    def get_device_uuid(self, device_id: int = 0) -> str:
        # torch.hpu does not expose a device UUID; the device id is stable on a
        # host and is enough for the weight-cache / checkpoint-engine paths.
        return f"hpu-{device_id}"

    def get_device_capability(self, device_id: int = 0) -> DeviceCapability:
        return DeviceCapability(0, 0)

    def empty_cache(self) -> None:
        # habana_frameworks' torch.hpu has no empty_cache: the runtime owns the device pool and offers no release
        # call.  Raising here killed the scheduler on /flush_cache (SERVING_PERFORMANCE.md 478).
        release = getattr(torch.hpu, "empty_cache", None)
        if release is not None:
            release()

    def synchronize(self) -> None:
        torch.hpu.synchronize()

    def get_available_memory(self, device_id: int = 0) -> tuple[int, int]:
        return torch.hpu.mem_get_info(device_id)

    def is_pin_memory_available(self, device=None) -> bool:
        return False


class HPUSRTPlatform(HPUDeviceMixin, SRTPlatform):
    """In-tree Intel Gaudi platform used by the HPU runtime."""

    def get_default_attention_backend(self) -> str:
        return "torch_native"

    def get_dispatch_key_name(self) -> str:
        return "hpu"

    def get_speculative_cache_locs_fn(self):
        """The speculative KV-cache-location allocation for Gaudi.

        The shared dispatch in ``kernels/ops/speculative/cache_locs.py``
        allocates and returns only for cuda, hip, musa and xpu, and returns
        ``None`` for any other device, which the DSpark planner then calls
        ``.view`` on (STEP_LATENCY_NOTES.md 6.227).
        """
        from sglang.srt.mem_cache.allocation import assign_extend_cache_locs_hpu

        return assign_extend_cache_locs_hpu

    def supports_fp8(self) -> bool:
        return True

    def support_cuda_graph(self) -> bool:
        # Gaudi graph capture/replay is not wired for the supported contract
        # yet; the HPU graph runner and its capture device list are not present.
        return False

    def support_piecewise_cuda_graph(self) -> bool:
        return False
