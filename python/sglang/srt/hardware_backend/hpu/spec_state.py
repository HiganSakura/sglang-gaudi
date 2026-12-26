"""Committing the GDN state of a verified speculative step on Gaudi.

After verify, request b keeps the state after its last accepted token: step last[b] of the per-step verify buffers
(intermediate_ssm [L, spec, k + 1, ...], intermediate_conv_window [L, spec, k + 1, ...]) goes to its pool slot. The
generic scatter is a Triton kernel or an indexed write over the whole pool, which on HPU materializes gigabytes of
temporaries a slot; here each layer's slot rows take an index_copy_ into that layer's contiguous slice.
"""

from typing import Callable, Optional

import torch

from sglang.srt.environ import envs
from sglang.srt.utils import is_hpu

# The commit of a verify program that keeps each step in its own buffers, not in the speculative state's intermediate
# ones (the Qwen3.8 AOT runtime, the Qwen4 program): (slots, last[, track_slots, steps_to_track]) -> None.
_aot_commit: Optional[Callable[[torch.Tensor, torch.Tensor], None]] = None


def aot_owns_verify_state() -> bool:
    """Gaudi with the Qwen3.8 AOT runtime: its verify program keeps each step's state in its own buffers (sized by the
    verify batch, not by the running requests), so the speculative pools' per-request intermediate state is unused."""
    return is_hpu() and envs.SGLANG_HPU_QWEN38_AOT_DIR.get() is not None


# The whole post-verify commit of a verify program that owns every per-step state it keeps (the Gaudi Qwen4 program:
# GDN, n-gram conv and history), called by spec_utils.commit_mamba_states_after_verify: (batch, accept_lens) -> None.
program_commit: Optional[Callable] = None


def set_aot_commit(commit: Callable[[torch.Tensor, torch.Tensor], None]) -> None:
    global _aot_commit
    _aot_commit = commit


def _commit(pool: torch.Tensor, steps: torch.Tensor, slots: torch.Tensor, last: torch.Tensor) -> None:
    """pool [L, slots, ...] <- steps [L, rows, k + 1, ...] at (row b, step last[b]) for b with last[b] >= 0."""
    keep = last >= 0
    rows = torch.arange(last.shape[0], device=last.device)[keep]
    dst = slots.long()[keep]
    if dst.numel() == 0:
        return
    picked = steps[:, rows, last.long()[keep]]  # [L, kept, ...]
    for layer in range(pool.shape[0]):
        pool[layer].index_copy_(0, dst, picked[layer].to(pool.dtype))


def commit_verify_states(
    mamba_caches, slots: torch.Tensor, last: torch.Tensor, track_slots, steps_to_track=None
) -> None:
    """`scatter_mamba_states_after_mtp_verify` for Gaudi: the accepted step's SSM state and conv window per request,
    and with mamba radix tracking (extra_buffer) the step whose length lands on the track grid into the request's
    track slot (``steps_to_track`` -1: none)."""
    if _aot_commit is not None:
        # A Gaudi verify program that keeps each step in its own buffers commits from them (the Qwen3.8 AOT runtime,
        # untracked; the Qwen4 program, tracked too).
        if track_slots is None:
            _aot_commit(slots, last)
        else:
            _aot_commit(slots, last, track_slots, steps_to_track)
        return
    targets = [(slots, last)]
    if track_slots is not None:
        if steps_to_track is None:
            raise ValueError("tracked verify commit needs the step to track")
        targets.append((track_slots, steps_to_track))
    for dst, step in targets:
        if mamba_caches.temporal.numel() > 0:
            _commit(mamba_caches.temporal, mamba_caches.intermediate_ssm, dst, step)
        for conv, windows in zip(mamba_caches.conv, mamba_caches.intermediate_conv_window):
            _commit(conv, windows, dst, step)
