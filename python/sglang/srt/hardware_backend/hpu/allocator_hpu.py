"""HPU (Intel Gaudi) paged KV-pool allocator.

The stock :class:`PagedTokenToKVPoolAllocator` allocates through the CUDA
Triton kernels ``alloc_extend_kernel`` / ``alloc_decode_kernel``.  Gaudi does
not have those kernels, so this subclass keeps the same page bookkeeping and
computes the per-token indices with device-agnostic PyTorch, mirroring the
NPU allocator's split between kernel and naive paths.

``alloc_extend`` builds its token->slot map on the host instead of the device.
Gaudi lazy mode packs every graph input into a 16-bit argument spec and
refuses an input whose device buffer is not materialised ("ValidateSyncInput
Tensors tensor_data is empty"); the ``searchsorted`` + fancy-index form of
``alloc_extend_naive`` feeds tensors produced by an earlier launch straight
back in, which trips that check on the first prefill.  The extend batch's
metadata is tiny (one entry per request), so the arithmetic runs on the pinned
host mirror and the finished map is copied over in one go.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from sglang.srt.mem_cache.allocator import PagedTokenToKVPoolAllocator
from sglang.srt.utils import get_num_new_pages

if TYPE_CHECKING:
    from sglang.srt.mem_cache.memory_pool import KVCache


def alloc_extend_host(
    prefix_lens_cpu,
    seq_lens_cpu,
    last_loc,
    free_pages,
    extend_num_tokens,
    page_size,
):
    """Host-side equivalent of :func:`alloc_extend_naive`.

    Returns ``(token_slots, pages_used)`` as plain Python objects.  ``last_loc``
    and ``free_pages`` are host lists: the per-request last slot and the pool's
    free page ids in allocation order.
    """
    prefix_lens = prefix_lens_cpu.tolist()
    seq_lens = seq_lens_cpu.tolist()
    assert len(prefix_lens) == len(seq_lens) == len(last_loc)

    out = []
    page = 0
    for prefix_len, seq_len, loc in zip(prefix_lens, seq_lens, last_loc):
        prefix_len = int(prefix_len)
        seq_len = int(seq_len)
        extend_len = seq_len - prefix_len
        if extend_len <= 0:
            continue

        ceil_prefix = -(-prefix_len // page_size) * page_size
        num1 = min(seq_len, ceil_prefix) - prefix_len
        out.extend(range(loc + 1, loc + 1 + num1))
        if num1 == extend_len:
            continue

        floor_seq = seq_len // page_size * page_size
        num2 = floor_seq - ceil_prefix
        num3 = seq_len - floor_seq
        assert num2 % page_size == 0
        full_pages = num2 // page_size
        for page_id in free_pages[page : page + full_pages]:
            base = page_id * page_size
            out.extend(range(base, base + page_size))
        page += full_pages
        if num3 > 0:
            base = free_pages[page] * page_size
            out.extend(range(base, base + num3))
            page += 1

    assert len(out) == extend_num_tokens, (len(out), extend_num_tokens)
    return out, page


class HPUPagedTokenToKVPoolAllocator(PagedTokenToKVPoolAllocator):
    """Page allocator that avoids the CUDA Triton allocator kernels."""

    def __init__(
        self,
        size: int,
        page_size: int,
        dtype: torch.dtype,
        device: str,
        kvcache: "KVCache",
        need_sort: bool,
    ):
        super().__init__(size, page_size, dtype, device, kvcache, need_sort)
        self.roundup = page_size - 1
        # Host mirror of the free list.  ``alloc_extend_host`` needs page ids as Python ints, and
        # under the lazy frontend a device read there fails ("ValidateSyncInputTensors tensor_data
        # is empty").  The mirror is truncated in step with ``free_pages`` and rebuilt whenever its
        # length disagrees - i.e. after a merge - so no device read happens on the steady-state path
        # (SERVING_PERFORMANCE.md 273-277).
        self._host_free = None

    def alloc_extend(
        self,
        prefix_lens: torch.Tensor,
        prefix_lens_cpu: torch.Tensor,
        seq_lens: torch.Tensor,
        seq_lens_cpu: torch.Tensor,
        last_loc: torch.Tensor,
        extend_num_tokens: int,
        num_new_pages: int = None,
        last_loc_cpu: torch.Tensor = None,
    ):
        if self.debug_mode:
            assert torch.all(
                (last_loc + 1) % self.page_size == prefix_lens % self.page_size
            )

        if num_new_pages is None:
            num_new_pages = get_num_new_pages(
                seq_lens=seq_lens_cpu,
                page_size=self.page_size,
                prefix_lens=prefix_lens_cpu,
            )
        if num_new_pages > len(self.free_pages):
            self.merge_and_sort_free()
        if num_new_pages > len(self.free_pages):
            return None

        # ``last_loc`` is a device tensor and ``tolist()`` needs its value on the host.  Under the
        # lazy frontend the producing graph is not guaranteed to have been flushed at this point,
        # and the read then fails with "ValidateSyncInputTensors tensor_data is empty" - the same
        # class of failure as the engram gather (SERVING_PERFORMANCE.md 269/273).  Flushing here
        # makes the read explicit instead of incidental; it is a no-op under eager.
        from sglang.srt.hardware_backend.hpu.lazy import (
            flush_lazy_graph as _flush_alloc,
        )

        _flush_alloc("alloc-extend-last-loc")
        from sglang.srt.hardware_backend.hpu.lazy import (
            lazy_mode_enabled as _lazy_on,
        )

        if not _lazy_on():
            # Eager: the device read is fine and this is exactly the behaviour it always had.
            _free_pages_host = self._read_free_pages(self.free_pages[:num_new_pages])
        else:
            if self._host_free is None or len(self._host_free) != len(self.free_pages):
                _flush_alloc("alloc-host-mirror-rebuild")
                self._host_free = self._read_free_pages(self.free_pages)
            _free_pages_host = self._host_free[:num_new_pages]
        values, pages_used = alloc_extend_host(
            prefix_lens_cpu,
            seq_lens_cpu,
            (last_loc_cpu if last_loc_cpu is not None else last_loc).tolist(),
            _free_pages_host,
            extend_num_tokens,
            self.page_size,
        )
        assert pages_used == num_new_pages, (
            "extend allocation consumed "
            f"{pages_used} pages but get_num_new_pages predicted {num_new_pages}"
        )
        # The lazy H2D reads the host buffer at launch, so keep it referenced
        # until the graph that consumes it has run (the next mark_step).
        self._extend_host_values = torch.tensor(values, dtype=torch.int64)
        out_indices = self._extend_host_values.to(self.device)

        if self.debug_mode:
            assert len(torch.unique(out_indices)) == len(out_indices)

        self.free_pages = self.free_pages[num_new_pages:]
        if self._host_free is not None:
            self._host_free = self._host_free[num_new_pages:]
        return out_indices.int()

    def _read_free_pages(self, pages: torch.Tensor) -> list:
        """``pages`` on the host, failing closed on a page id outside the pool: something wrote into the free list's
        memory, and the error names the step-program bindings that overlap it."""
        host = pages.tolist()
        if host and (min(host) < 1 or max(host) > self.num_pages):
            from sglang.srt.hardware_backend.hpu.dsv4.step_replay import bindings_overlapping

            start = pages.untyped_storage().data_ptr()
            end = start + pages.untyped_storage().nbytes()
            bad = next(page for page in host if not 1 <= page <= self.num_pages)
            raise RuntimeError(
                f"free list holds page {bad} ({bad:#x}) outside 1..{self.num_pages}; its memory "
                f"{start:#x}-{end:#x} overlaps step-program bindings: {bindings_overlapping(start, end)}"
            )
        return host

    def can_alloc_decode_host(self, seq_lens: list) -> bool:
        """Whether :meth:`alloc_decode_host` has the pages for ``seq_lens`` (merging the released ones if needed)."""
        num_new_pages = sum(length % self.page_size == 1 for length in seq_lens)
        if num_new_pages > len(self.free_pages):
            self.merge_and_sort_free()
        return num_new_pages <= len(self.free_pages)

    def alloc_decode_host(self, seq_lens: list, last_loc: list) -> list:
        """:meth:`alloc_decode` on host ints: ``seq_lens`` are the lengths including the new token, ``last_loc`` each
        request's previous slot.  A new page is taken from the host free-list mirror, rebuilt (one device read) only
        when it has fallen out of step with ``free_pages``; check :meth:`can_alloc_decode_host` first.
        """
        need = [length % self.page_size == 1 for length in seq_lens]
        num_new_pages = sum(need)
        if num_new_pages == 0:
            return [loc + 1 for loc in last_loc]
        if self._host_free is None or len(self._host_free) != len(self.free_pages):
            self._host_free = self._read_free_pages(self.free_pages)
        pages = iter(self._host_free[:num_new_pages])
        out = [next(pages) * self.page_size if new else loc + 1 for new, loc in zip(need, last_loc)]
        self.free_pages = self.free_pages[num_new_pages:]
        self._host_free = self._host_free[num_new_pages:]
        return out

    def alloc_decode(
        self,
        seq_lens: torch.Tensor,
        seq_lens_cpu: torch.Tensor,
        last_loc: torch.Tensor,
    ):
        if self.debug_mode:
            assert torch.all(
                (last_loc + 2) % self.page_size == seq_lens % self.page_size
            )

        num_new_pages = get_num_new_pages(
            seq_lens=seq_lens_cpu,
            page_size=self.page_size,
            decode=True,
        )

        if num_new_pages > len(self.free_pages):
            self.merge_and_sort_free()
        if num_new_pages > len(self.free_pages):
            return None

        if num_new_pages == 0:
            # Every request continues inside its current page, so its slot is the next one.  The page bookkeeping
            # below is ~6 eager device ops, each ~75-130 us of eager-pipeline time on Gaudi, run twice a decode step
            # (full and SWA pools) for a result that is just this (SERVING_PERFORMANCE.md 405).
            return (last_loc + 1).int()

        need_new_pages = (seq_lens % self.page_size == 1).int()
        end_new_pages = torch.cumsum(need_new_pages, 0)
        start_new_pages = end_new_pages - need_new_pages
        if num_new_pages == 0:
            out_indices = last_loc + 1
        else:
            start_new_pages = start_new_pages.clamp(max=num_new_pages - 1)
            out_indices = (last_loc + 1) * (1 - need_new_pages) + self.free_pages[
                start_new_pages
            ] * self.page_size * need_new_pages

        if self.debug_mode:
            assert len(torch.unique(out_indices)) == len(out_indices)

        self.free_pages = self.free_pages[num_new_pages:]
        if self._host_free is not None:
            self._host_free = self._host_free[num_new_pages:]
        return out_indices.int()
