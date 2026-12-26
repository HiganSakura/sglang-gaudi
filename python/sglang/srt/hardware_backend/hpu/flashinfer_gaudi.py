"""Optional FlashInfer-Gaudi bridge for DeepSeek V4.1.

The bridge is deliberately small: kernel packages are installed separately
from SGLang, and callers must request an operation explicitly.  This keeps
the CUDA FlashInfer namespace isolated and makes missing native operators
fail with an actionable error instead of silently selecting a CUDA path.

The Gaudi package (``flashinfer_gaudi``) is an optional dependency.  It is a
*capability probe*, not the kernel source for the V4.1 compute path: the
supported Gaudi attention path runs the native ``custom_deepseek_v41_*``
extension (see ``dsv4/native.py``), and this module only reports what the
vendor package offers so a partial install fails with an actionable error
instead of silently falling back.  ``require_package`` / ``require_v41_mla``
are the explicit, fail-closed entry points for a future wiring; nothing on
the current path imports the vendor kernels.
"""

from __future__ import annotations

from importlib import import_module
from importlib.util import find_spec
from typing import Any

import msgspec

_PACKAGE = "flashinfer_gaudi"


class FlashInferGaudiUnavailable(RuntimeError):
    """Raised when the optional Gaudi kernel package is unavailable."""


class FlashInferGaudiCapabilities(msgspec.Struct, frozen=True):
    mla_prefill: bool
    mla_decode: bool
    paged_kv: bool
    fp8: bool


def is_available() -> bool:
    """Whether the optional ``flashinfer_gaudi`` package can be imported.

    Uses ``find_spec`` so importing SGLang never imports Habana native
    libraries as a side effect.
    """
    return find_spec(_PACKAGE) is not None


def require_package() -> Any:
    """Import and return the optional Gaudi package, or fail closed."""
    if not is_available():
        raise FlashInferGaudiUnavailable(
            "the optional 'flashinfer_gaudi' package is not installed; "
            "Gaudi DeepSeek-V4.1 execution requires its native libraries."
        )
    import flashinfer_gaudi

    return flashinfer_gaudi


def _has_callable(module_name: str, name: str) -> bool:
    """Whether ``module_name.name`` is importable and callable.

    The installed Gaudi package does not always advertise MLA in its capability
    dict, so probe the ``mla`` submodule directly when the keys are absent.
    """
    try:
        module = import_module(module_name)
    except Exception:
        return False
    return callable(getattr(module, name, None))


def capabilities() -> FlashInferGaudiCapabilities:
    if not is_available():
        return FlashInferGaudiCapabilities(False, False, False, False)
    from flashinfer_gaudi import get_capabilities

    values: dict[str, Any] = get_capabilities()
    native = values.get("native", {}) or {}
    # The reference package exposes `mla.sparse_mla_prefill` but no
    # `mla_prefill` capability key, so fall back to probing the submodule.
    mla_prefill = bool(values.get("mla_prefill", native.get("mla_prefill", False)))
    if not mla_prefill:
        mla_prefill = _has_callable("flashinfer_gaudi.mla", "sparse_mla_prefill")
    mla_decode = bool(values.get("mla_decode", native.get("mla_decode", False)))
    paged_kv = bool(values.get("paged_kv", native.get("paged_kv", False)))
    fp8 = bool(values.get("fp8", native.get("fp8", False)))
    if not fp8:
        fp8 = bool(native.get("block_fp8_linear")) or bool(
            native.get("block_fp8_dequant")
        )
    return FlashInferGaudiCapabilities(
        mla_prefill=mla_prefill,
        mla_decode=mla_decode,
        paged_kv=paged_kv,
        fp8=fp8,
    )


def require_v41_mla() -> Any:
    """Return the Gaudi MLA module for DeepSeek-V4.1, or fail closed."""
    if not is_available():
        raise FlashInferGaudiUnavailable(
            "DeepSeek-V4.1 Gaudi attention requires the optional "
            "flashinfer_gaudi package and its native libraries."
        )
    from flashinfer_gaudi import mla

    return mla


def backend_report() -> dict[str, Any]:
    """A small diagnostic dict for startup logging / capability reports."""
    report: dict[str, Any] = {
        "package": _PACKAGE,
        "available": is_available(),
    }
    if is_available():
        report["capabilities"] = {
            "mla_prefill": capabilities().mla_prefill,
            "mla_decode": capabilities().mla_decode,
            "paged_kv": capabilities().paged_kv,
            "fp8": capabilities().fp8,
        }
    return report
