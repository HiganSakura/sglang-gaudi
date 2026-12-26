"""HPU (Intel Gaudi) runtime helpers and server-argument defaults."""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING

from sglang.srt.arg_groups.overrides import declare_resolution, resolving_view

if TYPE_CHECKING:
    from sglang.srt.server_args import ServerArgs

logger = logging.getLogger(__name__)


def set_default_server_args(args: "ServerArgs") -> None:
    """Apply Gaudi-specific server-argument defaults.

    Only values the operator left unset are declared, so explicit flags and
    model-level overrides (for example the DeepSeek-V4.1 ``dsv4`` backend) win.
    """
    cfg = resolving_view(args)

    if cfg.attention_backend is None:
        declare_resolution(
            args,
            "set_default_server_args",
            attention_backend="torch_native",
        )
    if cfg.sampling_backend is None:
        declare_resolution(
            args,
            "set_default_server_args",
            sampling_backend="pytorch",
        )
    # Gaudi collects over HCCL; the CUDA custom all-reduce path is unavailable.
    declare_resolution(
        args,
        "set_default_server_args",
        disable_custom_all_reduce=True,
    )
