"""Pre-flight runtime checks for the Gaudi DeepSeek-V4.1 launcher.

These checks run in the launcher process *before* it re-execs the server, so
they must not import PyTorch or the Habana bridge.  They only inspect the
environment and the installed packages, which keeps them cheap and reusable in
CPU-only CI.
"""

from __future__ import annotations

import os
from importlib.util import find_spec
from typing import Optional

import msgspec

BRIDGE_MODULE = "habana_frameworks.torch.hpu"
FLASHINFER_GAUDI_MODULE = "flashinfer_gaudi"
VISIBLE_MODULES_ENV = "HABANA_VISIBLE_MODULES"
# The Gaudi graph compiler cannot lower even a trivial op without a kernel
# database; leaving this unset makes the first device op fail with
# "Graph compile failed".
KERNEL_DB_ENV = "GC_KERNEL_PATH"


class RuntimeCheckResult(msgspec.Struct, frozen=True):
    errors: tuple[str, ...]
    warnings: tuple[str, ...]

    @property
    def ok(self) -> bool:
        return not self.errors

    def as_dict(self) -> dict:
        return {
            "ok": self.ok,
            "errors": list(self.errors),
            "warnings": list(self.warnings),
        }


def _module_available(name: str) -> bool:
    """``find_spec`` for a dotted name raises when a parent is missing."""
    try:
        return find_spec(name) is not None
    except (ImportError, ModuleNotFoundError, ValueError):
        return False


def visible_modules() -> Optional[list[str]]:
    """Return the ``HABANA_VISIBLE_MODULES`` module ids, or None if unset."""
    raw = os.environ.get(VISIBLE_MODULES_ENV)
    if raw is None:
        return None
    return [module.strip() for module in raw.split(",") if module.strip()]


def check_gaudi_runtime(
    *,
    world_size: int,
    require_bridge: bool = True,
    require_flashinfer_gaudi: bool = False,
) -> RuntimeCheckResult:
    """Validate the Gaudi runtime environment for ``world_size`` ranks.

    ``world_size`` is ``tp_size * pp_size``.  The check never imports the
    bridge or the native package; it only verifies that they are installed and
    that the device module selection is consistent.
    """
    errors: list[str] = []
    warnings: list[str] = []

    if require_bridge and not _module_available(BRIDGE_MODULE):
        errors.append(
            f"the Habana PyTorch bridge ('{BRIDGE_MODULE}') is not importable; "
            "install the Gaudi software stack before serving on HPU."
        )

    modules = visible_modules()
    if modules is None:
        warnings.append(
            f"{VISIBLE_MODULES_ENV} is not set; the launcher cannot verify that "
            f"exactly {world_size} Gaudi modules are selected."
        )
    else:
        if len(modules) != world_size:
            errors.append(
                f"{VISIBLE_MODULES_ENV} lists {len(modules)} module ids, but the "
                f"contract needs {world_size}."
            )
        if len(set(modules)) != len(modules):
            errors.append(f"{VISIBLE_MODULES_ENV} contains duplicate module ids.")

    if require_flashinfer_gaudi and not _module_available(FLASHINFER_GAUDI_MODULE):
        errors.append(
            f"the optional '{FLASHINFER_GAUDI_MODULE}' package is not installed; "
            "DeepSeek-V4.1 on Gaudi requires its native MLA kernels."
        )

    if not os.environ.get(KERNEL_DB_ENV):
        warnings.append(
            f"{KERNEL_DB_ENV} is not set; the Gaudi graph compiler will fail on "
            "the first device op. Point it at the Gaudi kernel database."
        )

    return RuntimeCheckResult(tuple(errors), tuple(warnings))
