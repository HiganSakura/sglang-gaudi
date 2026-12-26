# SPDX-License-Identifier: Apache-2.0
"""Intel Gaudi (HPU) platform for sglang-diffusion."""

import os
import subprocess
from typing import Any

import torch

from sglang.multimodal_gen import envs
from sglang.multimodal_gen.runtime.platforms.interface import (
    AttentionBackendEnum,
    DeviceCapability,
    Platform,
    PlatformEnum,
)
from sglang.multimodal_gen.runtime.utils.logging_utils import init_logger
from sglang.srt.platforms.hpu import (
    _register_hpu_device_backend,
    expand_recipe_cache_rank,
)

logger = init_logger(__name__)

_FUSED_SDPA_BACKEND = (
    "sglang.multimodal_gen.runtime.layers.attention.backends.hpu_fused_sdpa."
    "HPUFusedSDPABackend"
)
# The dense backends a model may name; on Gaudi each of them is the fused SDPA kernel.
_DENSE_BACKENDS = {
    None,
    AttentionBackendEnum.FA,
    AttentionBackendEnum.FA2,
    AttentionBackendEnum.TORCH_SDPA,
    AttentionBackendEnum.HPU_FUSED_SDPA,
}


def _visible_module_id(device_id: int) -> int:
    visible = os.environ.get("HABANA_VISIBLE_MODULES", "").strip()
    if not visible or visible == "all":
        return device_id
    return int(visible.split(",")[device_id])


def _module_memory(module_id: int) -> tuple[int, int]:
    """(used, total) bytes of a Gaudi module, every process's allocations included.

    torch.hpu.mem_get_info would acquire the card, and a Gaudi card belongs to one process: the launcher sizes the
    devices before any worker exists, so read hl-smi instead.
    """
    out = subprocess.run(
        ["hl-smi", "-Q", "module_id,memory.used,memory.total", "-f", "csv,noheader,nounits"],
        check=True,
        capture_output=True,
        text=True,
    ).stdout
    for line in out.splitlines():
        module, used_mib, total_mib = (field.strip() for field in line.split(","))
        if int(module) == module_id:
            return int(used_mib) << 20, int(total_mib) << 20
    raise RuntimeError(f"hl-smi lists no Gaudi module {module_id}")


class HpuPlatform(Platform):
    _enum = PlatformEnum.HPU
    device_name: str = "hpu"
    device_type: str = "hpu"
    dispatch_key: str = "HPU"
    device_control_env_var: str = "HABANA_VISIBLE_MODULES"

    def init_backend(self) -> None:
        _register_hpu_device_backend()

    @classmethod
    def is_float64_supported(cls) -> bool:
        return False

    def empty_cache(self) -> None:
        # The Habana runtime owns the device pool and offers no release call (torch.hpu has no empty_cache).
        pass

    def resolve_dtype(self, dtype: torch.dtype) -> torch.dtype:
        # Gaudi2's 16-bit format is BF16: FP16 recipes (e.g. MiniMax-H3's fp16-autocast VAE decode) produce NaNs.
        return torch.bfloat16 if dtype is torch.float16 else dtype

    def tensor_on_device(self, t: torch.Tensor) -> bool:
        return t.device.type == "hpu"

    def get_device(self, local_rank: int) -> torch.device:
        return torch.device("hpu", local_rank)

    @classmethod
    def set_device(cls, device: torch.device) -> None:
        # Synapse reads the recipe cache path when the device is acquired and refuses "{rank}" in it.
        expand_recipe_cache_rank(device.index)
        torch.hpu.set_device(device)

    @classmethod
    def get_local_torch_device(cls) -> torch.device:
        return torch.device(f"hpu:{envs.LOCAL_RANK}")

    def get_torch_distributed_backend_str(self) -> str:
        return "hccl"

    def supports_distributed_device_id(self) -> bool:
        return False

    def get_torch_library_dispatch_key(self) -> str:
        return "HPU"

    @classmethod
    def get_device_capability(cls, device_id: int = 0) -> DeviceCapability | None:
        return None

    @classmethod
    def get_device_name(cls, device_id: int = 0) -> str:
        return str(torch.hpu.get_device_name(device_id))

    @classmethod
    def get_device_uuid(cls, device_id: int = 0) -> str:
        return f"hpu-module-{_visible_module_id(device_id)}"

    @classmethod
    def get_device_total_memory(cls, device_id: int = 0) -> int:
        return _module_memory(_visible_module_id(device_id))[1]

    @classmethod
    def is_async_output_supported(cls, enforce_eager: bool | None) -> bool:
        return True

    @classmethod
    def get_available_gpu_memory(
        cls,
        device_id: int | None = None,
        distributed: bool = False,
        empty_cache: bool = True,
        cpu_group: Any = None,
    ) -> float:
        if device_id is None:
            device_id = envs.LOCAL_RANK
        used, total = _module_memory(_visible_module_id(device_id))
        free_memory = total - used
        if distributed:
            import torch.distributed as dist

            tensor = torch.tensor(free_memory, dtype=torch.float32)
            dist.all_reduce(tensor, op=dist.ReduceOp.MIN, group=cpu_group)
            free_memory = float(tensor.item())
        return free_memory / (1 << 30)

    @classmethod
    def get_current_memory_usage(
        cls, device: torch.types.Device | None = None
    ) -> float:
        return float(torch.hpu.max_memory_allocated(device))

    @classmethod
    def get_attn_backend_cls_str(
        cls,
        selected_backend: AttentionBackendEnum | None,
        head_size: int,
        dtype: torch.dtype,
    ) -> str:
        if selected_backend not in _DENSE_BACKENDS:
            raise ValueError(
                f"attention backend {selected_backend} has no Gaudi implementation; "
                "use hpu_fused_sdpa"
            )
        return _FUSED_SDPA_BACKEND

    @classmethod
    def get_device_communicator_cls(cls) -> str:
        return (
            "sglang.multimodal_gen.runtime.distributed.device_communicators."
            "base_device_communicator.DeviceCommunicatorBase"
        )

    @classmethod
    def get_all_to_all_communicator_cls(cls) -> str:
        # Plain torch.distributed collectives on the device group, which run on HCCL; CpuCommunicator could
        # switch a TP group to a host shared-memory path.
        return cls.get_device_communicator_cls()

    @classmethod
    def enable_dit_layerwise_offload_by_default(cls) -> bool:
        # Layerwise offload stages weights through pinned host memory, which the Gaudi bridge does not provide.
        return False
