"""KV-cache layout selection for DeepSeek-V4.1 on Gaudi.

The upstream selector (``select_dsv4_kv_layout``) gates the V4.1 packed
layouts on an SM100/SM103 CUDA GPU, because only those FlashMLA kernels read
them.  Gaudi has neither FlashMLA nor an SM100 device, so this selector keeps
the V4 default and lets an operator opt into the V4.1 packed layouts for the
Gaudi MLA kernels explicitly.
"""

from __future__ import annotations

from typing import Optional, Tuple

from sglang.kernels.ops.attention.dsv4.kv_layout import KVLayout
from sglang.srt.environ import envs


def select_hpu_dsv4_kv_layout() -> Tuple[KVLayout, Optional[str]]:
    """Return ``(main_cache_layout, compressed_cache_option)`` for Gaudi.

    ``SGLANG_DSV4_KV_LAYOUT=v4`` (the default) or ``auto`` selects the V4
    packed layout; ``v41`` selects the 528-byte V4.1 packed layout.  The
    compressed-cache option follows ``SGLANG_DSV4_COMPRESSED_KV_LAYOUT`` with
    the same "auto" semantics as upstream.
    """
    mode = envs.SGLANG_DSV4_KV_LAYOUT.get().lower()
    option = envs.SGLANG_DSV4_COMPRESSED_KV_LAYOUT.get().lower()
    if option == "auto":
        option = None

    if mode == "v41":
        return KVLayout.V41, option
    if mode in ("v4", "auto"):
        return KVLayout.V4, option
    raise ValueError(f"unknown SGLANG_DSV4_KV_LAYOUT={mode!r}")
