"""Multi-card step programs saved across boots, so a boot launches its decode steps from Rust with no trace or record.

A program ``step_replay.ProgramReplay`` built is written here once: its recipes (``synRecipeSerialize``) and a manifest
of what every address is - a tensor reachable from the step's arguments (by path), an output (rebuilt from its
layout), a buffer the replay owns (by size), or a live tensor of the process by a name that is stable across boots
(a model parameter or buffer, a module's tensor attribute, the attention backend's state, a route-drop counter). The
next boot of the same code loads it on the variant's first call and binds those again. A program with an address
that has no stable name is not saved; one that fails to load is recorded as on a first boot.

Under ``SGLANG_HPU_PROGRAM_DIR`` (DeepSeek-V4.1 without it: ``<checkpoint>/rank-cache/step-programs``), then
``<code identity>/rank<r>/``; the code identity covers the native libraries, the bridge and the Python that builds
the step, so any change starts a new directory.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import pathlib
import shutil
from typing import Any, Optional

import torch

logger = logging.getLogger(__name__)

_SOURCES = (
    "models/deepseek_v4.py",
    "hardware_backend/hpu/moe.py",
    "hardware_backend/hpu/dsv4/capture.py",
    "hardware_backend/hpu/dsv4/attention.py",
    "hardware_backend/hpu/dsv4/step_replay.py",
    "hardware_backend/hpu/dsv4/program_store.py",
    "hardware_backend/hpu/attention/dsv4_backend.py",
    "distributed/device_communicators/hpu_communicator.py",
    "layers/dp_attention.py",
    "models/qwen3_5.py",
    "hardware_backend/hpu/gdn.py",
    "hardware_backend/hpu/gdn_native.py",
    "hardware_backend/hpu/decode_padding.py",
    "hardware_backend/hpu/regional_compile.py",
    "hardware_backend/hpu/linear_fp8_online.py",
    "hardware_backend/hpu/attention/paged_backend.py",
    "layers/attention/linear/kernels/gdn_hpu.py",
)
_IDENTITY: dict = {}
_HANDLES: dict = {}
# How deep the name walk goes below a module's attribute or the attention backend: Qwen's GDN pools sit at
# attn.linear_attn_backend.req_to_token_pool.mamba_pool.mamba_cache.<field>.
_NAME_DEPTH = 6


def _code_identity() -> str:
    """A hash of everything that decides a step program's recipes and addresses (computed once)."""
    if "value" in _IDENTITY:
        return _IDENTITY["value"]
    digest = hashlib.sha1()
    srt = pathlib.Path(__file__).resolve().parents[3]
    for source in _SOURCES:
        digest.update(source.encode())
        digest.update((srt / source).read_bytes())
    libraries = []
    for variable in ("SGLANG_HPU_DSV4_NATIVE_LIBRARY_DIR", "SGLANG_HPU_QWEN38_NATIVE_DIR"):
        native = os.environ.get(variable, "")
        libraries += sorted(pathlib.Path(native).glob("*.so")) if native else []
    import habana_frameworks.torch as htorch

    libraries += sorted(pathlib.Path(htorch.__file__).parent.glob("lib/libhabana_pytorch*.so"))
    for library in libraries:
        stat = library.resolve().stat()
        digest.update(f"{library.name}:{stat.st_size}:{stat.st_mtime_ns}".encode())
    for name in sorted(os.environ):
        if name.startswith(("SGLANG_HPU", "SGLANG_SHARED", "PT_HPU")):
            digest.update(f"{name}={os.environ[name]}".encode())
    _IDENTITY["value"] = digest.hexdigest()[:16]
    return _IDENTITY["value"]


def variant_dir(name: str) -> Optional[pathlib.Path]:
    """Where the program of the step variant ``name`` is kept, or None with no program directory."""
    from sglang.srt.environ import envs
    from sglang.srt.hardware_backend.hpu.dsv4.host_tier import _rank_cache_root

    root = envs.SGLANG_HPU_PROGRAM_DIR.get()
    if root is None:
        raw = os.environ.get("SGLANG_HPU_DSV41_RAW_DIR", "").strip()
        if not raw:
            return None
        root = pathlib.Path(_rank_cache_root(raw)) / "step-programs"
    rank = torch.distributed.get_rank() if torch.distributed.is_initialized() else 0
    key = hashlib.sha1(name.encode()).hexdigest()[:16]
    return pathlib.Path(root) / _code_identity() / f"rank{rank}" / key


def _walk(value, name: str, depth: int, found: dict, seen: set) -> None:
    if isinstance(value, torch.Tensor):
        if value.device.type == "hpu" and value.numel() > 0:
            found.setdefault(name, value)
        return
    if depth == 0 or id(value) in seen or isinstance(value, (torch.nn.Module, str, bytes, int, float, bool, type)):
        return
    seen.add(id(value))
    if isinstance(value, (list, tuple)):
        for index, item in enumerate(value):
            _walk(item, f"{name}.{index}", depth - 1, found, seen)
    elif isinstance(value, dict):
        for key, item in value.items():
            # A cache keyed by (name, length) - the attention state's RoPE buckets - names its entries by both.
            if isinstance(key, tuple) and all(isinstance(part, (str, int)) for part in key):
                key = "|".join(str(part) for part in key)
            if isinstance(key, (str, int)):
                _walk(item, f"{name}.{key}", depth - 1, found, seen)
    else:
        fields = getattr(value, "__dict__", None)
        if fields is None and hasattr(type(value), "__slots__"):
            fields = {slot: getattr(value, slot, None) for slot in type(value).__slots__}
        for field, item in (fields or {}).items():
            _walk(item, f"{name}.{field}", depth - 1, found, seen)


def named_tensors(model: torch.nn.Module) -> dict:
    """Every card tensor of the process with a name a later boot gives the same tensor."""
    from sglang.srt.hardware_backend.hpu.moe import _ROUTE_DROPS
    from sglang.srt.model_executor.forward_context import get_attn_backend

    found: dict = {}
    seen: set = set()
    # Only the card's: the engram table is a host parameter.
    for name, tensor in model.named_parameters(remove_duplicate=False):
        _walk(tensor, f"param.{name}", 1, found, seen)
    for name, tensor in model.named_buffers(remove_duplicate=False):
        _walk(tensor, f"buffer.{name}", 1, found, seen)
    for module_name, module in model.named_modules():
        for field, value in vars(module).items():
            if field not in ("_parameters", "_buffers", "_modules"):
                _walk(value, f"module.{module_name}.{field}", _NAME_DEPTH, found, seen)
    _walk(get_attn_backend(), "attn", _NAME_DEPTH, found, seen)
    for index, counter in enumerate(_ROUTE_DROPS):
        found.setdefault(f"route_drops.{index}", counter)
    return found


def name_index(model: torch.nn.Module):
    """``(starts, entries)``: each named tensor's storage range, sorted, for :func:`lookup`."""
    from sglang.srt.hardware_backend.hpu.dsv4.step_replay import _storage_range

    entries = sorted((*_storage_range(tensor), name) for name, tensor in named_tensors(model).items())
    return [start for start, _, _ in entries], entries


def lookup(index, address: int) -> Optional[tuple[str, int, int]]:
    """``(name, offset, storage bytes)`` of the named tensor whose storage holds ``address``, or None. The size is
    what a later boot checks the name against: a lazily filled cache can give one name another tensor there."""
    import bisect

    starts, entries = index
    position = bisect.bisect_right(starts, address) - 1
    # Several storages can start below the address; the one that holds it is among the nearest.
    for start, end, name in reversed(entries[max(0, position - 64) : position + 1]):
        if start <= address < end:
            return name, address - start, end - start
    return None


def output_spec(value) -> Any:
    """The layout of a program's outputs: enough to allocate them again with the same storage and view."""
    if value is None:
        return None
    if isinstance(value, torch.Tensor):
        return {
            "shape": list(value.shape), "stride": list(value.stride()), "offset": value.storage_offset(),
            "dtype": str(value.dtype).removeprefix("torch."), "storage": value.untyped_storage().nbytes(),
        }
    if isinstance(value, (list, tuple)):
        return {"list" if isinstance(value, list) else "tuple": [output_spec(item) for item in value]}
    raise TypeError(f"a step output of type {type(value).__name__} cannot be saved")


def build_outputs(spec) -> Any:
    if spec is None:
        return None
    if "shape" in spec:
        dtype = getattr(torch, spec["dtype"])
        storage = torch.empty(spec["storage"], dtype=torch.uint8, device="hpu")
        return storage.view(dtype).as_strided(spec["shape"], spec["stride"], spec["offset"])
    items = [build_outputs(item) for item in spec.get("list", spec.get("tuple", []))]
    return items if "list" in spec else tuple(items)


def flatten_outputs(value) -> list:
    if isinstance(value, (list, tuple)):
        return [leaf for item in value for leaf in flatten_outputs(item)]
    return [value] if isinstance(value, torch.Tensor) else []


def handles() -> tuple[int, int]:
    """``(stream, communicator)`` for programs loaded in this process: a small program recorded here, once.

    Every rank calls this at its first step program call, which every rank reaches in the same step (idle ranks run
    their padding rows as a decode), so the probe's all-reduce meets all of them.
    """
    if "value" not in _HANDLES:
        from sglang.srt.distributed import tensor_model_parallel_all_reduce
        from sglang.srt.hardware_backend.hpu._native_moe import RecipeReplay, StepProgram

        probe = torch.zeros(8, dtype=torch.float32, device="hpu")
        RecipeReplay.arm("")
        probe = probe + 1
        tensor_model_parallel_all_reduce(probe)
        RecipeReplay.disarm()
        _HANDLES["value"] = StepProgram.take(0).handles()
        torch.hpu.synchronize()
    return _HANDLES["value"]


def save(directory: pathlib.Path, program, manifest: dict) -> None:
    """Writes the recipes and the manifest, under a temporary name renamed into place."""
    partial = directory.with_name(directory.name + f".{os.getpid()}.partial")
    shutil.rmtree(partial, ignore_errors=True)
    partial.mkdir(parents=True)
    manifest = dict(manifest, program=json.loads(program.save(str(partial))))
    (partial / "manifest.json").write_text(json.dumps(manifest))
    shutil.rmtree(directory, ignore_errors=True)
    os.replace(partial, directory)


def read(directory: pathlib.Path) -> Optional[dict]:
    path = directory / "manifest.json"
    return json.loads(path.read_text()) if path.exists() else None


def describe(address: int) -> str:
    """The live card tensor whose storage holds ``address`` and what refers to it (for a name the walk lacks)."""
    import gc

    from sglang.srt.hardware_backend.hpu.dsv4.step_replay import _storage_range, gc_visible

    with gc_visible():
        return _describe(address, gc, _storage_range)


def _describe(address: int, gc, _storage_range) -> str:
    from torch._subclasses.fake_tensor import FakeTensor

    for value in gc.get_objects():
        try:
            # Compiled graphs keep their traced example tensors alive: fake, never at an address, and each one's
            # storage query is a fake dispatch (with every prefill bucket compiled, minutes for one describe).
            if not (isinstance(value, torch.Tensor) and value.device.type == "hpu" and value.numel() > 0):
                continue
            if isinstance(value, FakeTensor):
                continue
            start, end = _storage_range(value)
        except (ReferenceError, RuntimeError):
            continue
        if start <= address < end:
            holders = []
            for referrer in gc.get_referrers(value):
                if isinstance(referrer, dict):
                    keys = [k for k, v in referrer.items() if v is value][:2]
                    owners = [type(o).__name__ for o in gc.get_referrers(referrer)
                              if getattr(o, "__dict__", None) is referrer][:2]
                    holders.append(f"dict{keys} of {owners}")
                else:
                    holders.append(type(referrer).__name__)
            return f"{tuple(value.shape)} {value.dtype}, held by {holders[:5]}"
    return "no live tensor"
