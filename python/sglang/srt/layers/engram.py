"""Engram: gated n-gram hash memory added to the hc residual stream.

The token map, hash multipliers and prime layout must match
sglang.kernels.ops.embeddings.engram_hash to produce identical hash ids.
"""

from __future__ import annotations

import ctypes
import errno
import glob
import logging
import mmap
import os
import re
import time
from typing import Optional

import msgspec
import numpy as np
import torch
from torch import nn

from sglang.kernels.ops.attention.dsv4.torch_quant import FP8_BLOCK_SIZE
from sglang.srt.hardware_backend.hpu.lazy import flush_lazy_graph
from sglang.kernels.ops.embeddings.engram_gate import fused_engram_gate
from sglang.kernels.ops.embeddings.engram_gather import engram_gather
from sglang.kernels.ops.embeddings.engram_hash import (
    MODE_DECODE,
    MODE_EXTEND,
    MODE_VERIFY,
    engram_commit_history,
    engram_hash_ids,
    engram_hash_ids_and_commit,
)
from sglang.srt.distributed import tensor_model_parallel_all_reduce
from sglang.srt.environ import envs
from sglang.srt.layers.dp_attention import (
    attn_cp_all_gather_into_tensor,
    dp_gather_replicate,
    dp_reduce_scatter_tensor,
    dp_scatter,
    get_global_dp_buffer_len,
    is_dp_gatherv_active,
)
from sglang.srt.layers.linear import ReplicatedLinear
from sglang.srt.layers.quantization.base_config import QuantizationConfig
from sglang.srt.managers.schedule_batch import MM_PAD_SHIFT_VALUE
from sglang.srt.model_executor.forward_batch_info import ForwardBatch
from sglang.srt.runtime_context import get_model, get_parallel, get_serving
from sglang.srt.utils import add_prefix, is_cuda, is_hpu
from sglang.srt.utils.hf_transformers.tokenizer import get_tokenizer

logger = logging.getLogger(__name__)


# ``is_hpu()`` resolved once, as a value.  ``hpu_is_available`` calls
# ``find_spec("habana_frameworks")``, which Dynamo refuses to trace, and the
# engram hash path asks it *inside* the decode capture - that probe was the
# first construct ``fullgraph=True`` refused (``STEP_LATENCY_NOTES.md`` 6.26,
# ``~/E115``).  ``is_hpu`` is ``lru_cache``-d but Dynamo ignores the cache and
# inlines the body, so the answer has to be a plain global: reading it is a
# guard, calling it is a break.  Resolving on the first call keeps the honest
# ordering (this module loads long before the platform is up); by the time the
# capture traces, the first call has already happened and the global is a
# constant.
#
# Only this module caches the probe.  The same hoist in ``mhc.py`` is *not*
# made: removing that break changes where the Sinkhorn loop's arithmetic
# lands, which drifts by ~0.05 and garbles a prompt (6.19, 6.24, ``~/E101``
# against ``~/E98``).
_HPU_PROBE: Optional[bool] = None


def _on_hpu() -> bool:
    """Whether this process runs on Gaudi, resolved on the first call."""
    global _HPU_PROBE
    if _HPU_PROBE is None:
        _HPU_PROBE = is_hpu()
    return _HPU_PROBE


# Timing probe only: replace the table lookup with a zero embedding so a boot
# can bound what the engram path costs the decode step.  It changes the served
# outputs by construction - the gate in ``STEP_LATENCY_NOTES.md`` does not
# apply to a run with this set - and exists because the 6.25 census bills one
# ``aten::_copy_from`` at ``_lookup`` at up to 19 ms and the number that decides
# whether the round trip is worth hoisting is the whole path's share of a step.

_MILLER_RABIN_WITNESSES = (2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37)


def _cuda_kernels(t: torch.Tensor) -> bool:
    """True where the Triton kernels apply; ROCm and CPU take the torch paths."""
    return t.is_cuda and is_cuda()


def _is_prime(n: int) -> bool:
    """Deterministic Miller-Rabin; exact for n < 3.3e24 with these witnesses."""
    if n < 2:
        return False
    for p in _MILLER_RABIN_WITNESSES:
        if n % p == 0:
            return n == p
    d, r = n - 1, 0
    while d % 2 == 0:
        d, r = d // 2, r + 1
    for a in _MILLER_RABIN_WITNESSES:
        x = pow(a, d, n)
        if x == 1 or x == n - 1:
            continue
        for _ in range(r - 1):
            x = x * x % n
            if x == n - 1:
                break
        else:
            return False
    return True


def _find_next_prime(start: int, seen_primes: set[int]) -> int:
    candidate = start + 1
    while not _is_prime(candidate) or candidate in seen_primes:
        candidate += 1
    return candidate


def build_compressed_token_map(tokenizer) -> tuple[list[int], int]:
    """Token id -> compressed id, plus the compressed vocab size. The size feeds every
    hash multiplier, so a mismatch rehashes the whole table."""
    from tokenizers import Regex, normalizers

    # A private-use sentinel keeps a lone-space token from collapsing to "" under Strip().
    sentinel = "\ue000"
    normalizer = normalizers.Sequence(
        [
            normalizers.NFKC(),
            normalizers.NFD(),
            normalizers.StripAccents(),
            normalizers.Lowercase(),
            normalizers.Replace(Regex(r"[ \t\r\n]+"), " "),
            normalizers.Replace(Regex(r"^ $"), sentinel),
            normalizers.Strip(),
            normalizers.Replace(sentinel, " "),
        ]
    )
    backend = tokenizer.backend_tokenizer
    key_to_new: dict[str, int] = {}
    lookup = [0] * len(tokenizer)
    for token_id in range(len(tokenizer)):
        text = backend.decode([token_id], skip_special_tokens=False)
        if "\ufffd" in text:
            # A partial UTF-8 byte token has nothing to normalize; key it by its raw form.
            key = backend.id_to_token(token_id)
        else:
            normalized = normalizer.normalize_str(text)
            key = normalized if normalized else text
        new_id = key_to_new.get(key)
        if new_id is None:
            new_id = len(key_to_new)
            key_to_new[key] = new_id
        lookup[token_id] = new_id
    return lookup, len(key_to_new)


def compute_hash_multipliers(
    layer_ids: tuple[int, ...], max_ngram_size: int, vocab_size: int
) -> torch.Tensor:
    """One odd multiplier per (layer, lookback) from a per-layer RNG, bounded so that
    token_id * multiplier fits in int64."""
    max_long = np.iinfo(np.int64).max
    multiplier_bound = max(1, (max_long // vocab_size) // 2)
    rows = []
    for layer_id in layer_ids:
        generator = np.random.default_rng(10007 * layer_id)
        values = generator.integers(
            low=0, high=multiplier_bound, size=(max_ngram_size,), dtype=np.int64
        )
        # Built on the host: the multipliers do not fit in int32, and an HPU
        # process would otherwise place this tensor on the device (and Gaudi
        # casts Long to Int, which overflows).
        rows.append(torch.tensor(values * 2 + 1, dtype=torch.int64, device="cpu"))
    return torch.stack(rows).to("cpu")


class EngramLayout(msgspec.Struct, frozen=True):
    max_ngram_size: int
    layer_ids: tuple[int, ...]
    num_embeddings: tuple[int, ...]
    primes: tuple[tuple[tuple[int, ...], ...], ...]  # [layer][n-gram size][head]
    n_heads: int
    head_dim: int

    @classmethod
    def from_config(cls, config) -> Optional[EngramLayout]:
        """Primes are drawn in (layer, n-gram size, head) order from one shared
        ascending sequence starting above engram_vocab_size - 1."""
        layer_ids = tuple(config.engram_layer_ids)
        if not layer_ids:
            return None
        max_ngram_size, n_heads = config.engram_max_ngram_size, config.engram_n_heads
        vocab_size = config.engram_vocab_size
        primes, seen = [], set()
        for _ in layer_ids:
            per_ngram = []
            for _ in range(max_ngram_size - 1):
                sizes, current = [], vocab_size - 1
                for _ in range(n_heads):
                    current = _find_next_prime(current, seen)
                    seen.add(current)
                    sizes.append(current)
                per_ngram.append(tuple(sizes))
            primes.append(tuple(per_ngram))
        return cls(
            max_ngram_size=max_ngram_size,
            layer_ids=layer_ids,
            num_embeddings=tuple(config.engram_num_embeddings),
            primes=tuple(primes),
            n_heads=n_heads,
            head_dim=config.engram_head_dim,
        )


def compute_engram_hash_ids(
    tokens: torch.Tensor,
    blocked: torch.Tensor,
    pad_id: int,
    token_map: torch.Tensor,
    multipliers: torch.Tensor,
    primes: torch.Tensor,
    offsets: torch.Tensor,
) -> torch.Tensor:
    """tokens [T, n]: column 0 is the token itself, column s its s-th predecessor;
    blocked [T, n] marks look-back that ran off the sequence start. Returns
    [T, n_engram_layers, (n - 1) * n_heads] row ids into each layer's table."""
    if _on_hpu():
        tokens = tokens.cpu()
        blocked = blocked.cpu()
        token_map = token_map.cpu()
        multipliers = multipliers.cpu()
        primes = primes.cpu()
        offsets = offsets.cpu()
    compressed = torch.where(blocked, pad_id, token_map[tokens]).to(torch.int64)
    # Explicit int64: the products are ~2**46 and Gaudi would otherwise run the
    # multiply in the buffer's narrower type (Long -> Int cast overflow).
    products = compressed.unsqueeze(1) * multipliers.to(torch.int64)
    # After step i the running xor is the (i + 1)-gram hash, bucketed by that
    # n-gram size's primes.
    rolling, hashes = products[..., 0], []
    for i in range(1, tokens.shape[-1]):
        rolling = torch.bitwise_xor(rolling, products[..., i])
        hashes.append(rolling.unsqueeze(-1) % primes[:, i - 1])
    return torch.cat(hashes, dim=-1) + offsets


class EngramHasher(nn.Module):
    """Hash ids for every token of a forward batch, [T, n_engram_layers, n_hash_cols]."""

    def __init__(
        self,
        layout: EngramLayout,
        tokenizer,
        pad_id: int,
        compressed_vocab_size: int,
    ):
        super().__init__()
        self.max_ngram_size = layout.max_ngram_size
        token_map, vocab_size = build_compressed_token_map(tokenizer)
        assert vocab_size == compressed_vocab_size, (
            f"the tokenizer normalizes to {vocab_size} distinct tokens but the config "
            f"expects {compressed_vocab_size}; every hash multiplier depends on it"
        )
        self.pad_id = token_map[pad_id]
        flat = [
            [p for per_ngram in layer for p in per_ngram] for layer in layout.primes
        ]
        offsets = np.array([np.cumsum([0, *sizes[:-1]]) for sizes in flat])
        multipliers = compute_hash_multipliers(
            layout.layer_ids, layout.max_ngram_size, vocab_size
        )
        if _on_hpu():
            # The hash constants are int64 values past int32 (the multipliers are
            # ~2^33), which Gaudi lazy mode cannot hold, and ``nn.Module.to`` would
            # move every registered buffer to the device. Keep them as plain host
            # attributes: the hash itself runs on the host (see ``_torch_hash_ids``).
            self.token_map = torch.tensor(token_map, dtype=torch.int32)
            self.multipliers = multipliers
            self.primes = torch.tensor(layout.primes, dtype=torch.int64)
            self.offsets = torch.tensor(offsets, dtype=torch.int64)
        else:
            self.register_buffer("token_map", torch.tensor(token_map), persistent=False)
            self.register_buffer("multipliers", multipliers, persistent=False)
            self.register_buffer(
                "primes", torch.tensor(layout.primes), persistent=False
            )
            self.register_buffer("offsets", torch.tensor(offsets), persistent=False)
        self.image_token_id: Optional[int] = None
        self.history: Optional[torch.Tensor] = None
        # Gaudi: a host copy of ``history``, kept equal to it, so a decode step
        # can hash without reading the device (``decode_hash_host``).  None
        # elsewhere, and dropped by any writer that does not keep it.
        self.history_host: Optional[torch.Tensor] = None
        self._host_hash_tables: Optional[tuple] = None
        self._numpy_tables: Optional[tuple] = None
        self._numpy_hash_checks = 3
        self._device_history_stale = False
        self.pad_row = 0

    def init_history(self, num_req_slots: int, device) -> None:
        """Allocate oldest-first history with a spare row for graph padding."""
        self.history = torch.zeros(
            num_req_slots + 1,
            self.max_ngram_size - 1,
            dtype=torch.int32,
            device=device,
        )
        self.history_host = (
            torch.zeros_like(self.history, device="cpu") if _on_hpu() else None
        )
        self.pad_row = num_req_slots

    def seed_history(self, slot: int, token_ids) -> None:
        """Write a request's last ``n - 1`` prompt tokens (oldest first) into its history row, device and host.

        What the prompt's extend commits, for a request whose prompt ran elsewhere: a decode instance that received
        the attention state from a prefill instance (``disaggregation/hpu_state``) never ran the extend, and its first
        decode step hashes against this row.  A prompt shorter than ``n - 1`` leaves the leading entries, which the
        position mask never reads.
        """
        if self.history is None:
            return
        width = self.max_ngram_size - 1
        tail = [int(token) for token in list(token_ids)[-width:]]
        row = torch.zeros(width, dtype=self.history.dtype)
        if tail:
            row[width - len(tail):] = torch.tensor(tail, dtype=self.history.dtype)
        self.history[slot] = row.to(self.history.device)
        if self.history_host is not None:
            self.history_host[slot] = row

    @classmethod
    def from_config(
        cls, config, layout: EngramLayout, *, image_token_id: Optional[int] = None
    ) -> EngramHasher:
        # The compressed token map is built with the HF normalizers, so the HF
        # tokenizer backend is used here whatever the serving backend is.
        tokenizer = get_tokenizer(
            get_serving().tokenizer_path,
            tokenizer_mode=get_serving().tokenizer_mode,
            trust_remote_code=get_model().trust_remote_code,
            revision=get_model().revision,
            tokenizer_backend="huggingface",
        )
        result = cls(
            layout,
            tokenizer,
            config.engram_pad_token_id,
            config.engram_compressed_vocab_size,
        )
        result.image_token_id = image_token_id
        return result

    def forward(
        self,
        input_ids: torch.Tensor,
        forward_batch: ForwardBatch,
        keep_host: bool = False,
    ) -> torch.Tensor:
        assert self.history is not None, "EngramHasher.init_history was not called"
        n = self.max_ngram_size
        num_tokens = input_ids.shape[0]
        if num_tokens == 0:
            return torch.empty(
                (0, self.primes.shape[0], self.offsets.shape[1]),
                dtype=torch.int64,
                device=input_ids.device,
            )
        mode = forward_batch.forward_mode
        req_slots = forward_batch.req_pool_indices
        bs = req_slots.shape[0]
        device = input_ids.device
        # Tokens at or past num_real are graph padding. History comes from
        # self.history via req_slots unless the scheduler supplied this extend's rows.
        num_real, block, row, starts = num_tokens, 1, None, None
        history, hist_via_slots = self.history, True
        if mode.is_decode():
            kmode = MODE_DECODE
            commit_rows, commit_last = req_slots, None
        elif mode.is_target_verify():
            block = int(forward_batch.spec_info.draft_token_num)
            assert num_tokens == bs * block, (
                "engram target-verify expects one equal block per request, got "
                f"{num_tokens} tokens for {bs} requests of {block}"
            )
            kmode = MODE_VERIFY
            commit_rows = commit_last = None
        else:
            assert mode.is_extend(), (
                f"engram serves extend, target-verify and decode, not {mode}"
            )
            lens = forward_batch.extend_seq_lens.to(torch.int64)
            starts = forward_batch.extend_start_loc.to(torch.int64)
            row = torch.repeat_interleave(torch.arange(bs, device=device), lens)
            num_real = row.shape[0]
            kmode = MODE_EXTEND
            if forward_batch.engram_history is not None:
                history, hist_via_slots = forward_batch.engram_history, False
            commit_rows = torch.where(lens > 0, req_slots, self.pad_row)
            commit_last = (starts + lens - 1).clamp(0, num_tokens - 1)

        if _cuda_kernels(input_ids):
            if kmode == MODE_DECODE:
                # out_cache_loc 0 marks the CUDA-graph padded rows that must not commit.
                assert forward_batch.out_cache_loc is not None
                return engram_hash_ids_and_commit(
                    input_ids,
                    forward_batch.positions,
                    history=self.history,
                    req_slots=req_slots,
                    out_cache_loc=forward_batch.out_cache_loc,
                    token_map=self.token_map,
                    multipliers=self.multipliers,
                    primes=self.primes,
                    offsets=self.offsets,
                    pad_id=self.pad_id,
                    image_token_id=self.image_token_id,
                    mm_pad_shift=MM_PAD_SHIFT_VALUE,
                )
            hash_ids, tokens = engram_hash_ids(
                input_ids,
                forward_batch.positions,
                mode=kmode,
                history=history,
                token_map=self.token_map,
                multipliers=self.multipliers,
                primes=self.primes,
                offsets=self.offsets,
                pad_id=self.pad_id,
                num_real=num_real,
                req_slots=req_slots if hist_via_slots else None,
                block=block,
                row=row,
                starts=starts,
                image_token_id=self.image_token_id,
                mm_pad_shift=MM_PAD_SHIFT_VALUE,
            )
        else:
            if _on_hpu() and hist_via_slots:
                # Gaudi cannot gather with an int64 index tensor; the host copy of
                # the history is used for the hash anyway.
                host_history = (
                    self.history_host if self.history_host is not None else history.cpu()
                )
                hist_rows = host_history[req_slots.cpu()]
            else:
                hist_rows = history[req_slots] if hist_via_slots else history
            hash_ids, tokens = self._torch_hash_ids(
                input_ids,
                forward_batch.positions,
                kmode,
                hist_rows,
                num_real,
                block,
                row,
                starts,
                keep_host=keep_host,
            )
        if commit_rows is not None:
            # Padded rows must not overwrite a live request's history.
            last_tokens = tokens if commit_last is None else tokens[commit_last]
            out_loc = forward_batch.out_cache_loc
            if out_loc is not None:
                if commit_last is not None:
                    out_loc = out_loc[commit_last]
                commit_rows = torch.where(out_loc == 0, self.pad_row, commit_rows)
            self.history[commit_rows] = (
                last_tokens[:, : n - 1].flip(-1).to(self.history.dtype)
            )
            if self.history_host is not None:
                self.history_host[commit_rows.cpu()] = (
                    last_tokens[:, : n - 1].flip(-1).to(torch.int32).cpu()
                )
        from sglang.srt.environ import envs

        path = envs.SGLANG_HPU_DSV4_DEBUG_ENGRAM_HASH.get()
        if path and kmode == MODE_EXTEND:
            import hashlib
            import json

            ids = hash_ids.detach().cpu()
            pos = forward_batch.positions.cpu().tolist()
            digests = [hashlib.sha1(ids[i].numpy().tobytes()).hexdigest()[:12] for i in range(num_real)]
            with open(path, "a") as handle:
                handle.write(json.dumps({"positions": pos[:num_real], "digests": digests,
                                         "history": history.cpu().tolist() if torch.is_tensor(history) else None}) + "\n")
        return hash_ids

    def _hash_tables(self) -> tuple:
        """``token_map``, ``multipliers``, ``primes`` and ``offsets`` where the hash runs.

        On Gaudi the hash runs on the host, so the device buffers are copied there once and kept: copying them per
        call was three device-to-host reads (one vocabulary-sized) and a pipeline drain each, every decode step
        (SERVING_PERFORMANCE.md 395).
        """
        if not _on_hpu():
            return self.token_map, self.multipliers, self.primes, self.offsets
        if self._host_hash_tables is None:
            self._host_hash_tables = tuple(
                t.cpu() for t in (self.token_map, self.multipliers, self.primes, self.offsets)
            )
        return self._host_hash_tables

    def decode_hash_host(
        self,
        tokens: torch.Tensor,
        positions: torch.Tensor,
        slots: torch.Tensor,
        slots_device: torch.Tensor,
    ) -> torch.Tensor:
        """Hash one decode step on the host and commit its history, reading nothing off the device.

        ``tokens``, ``positions`` and ``slots`` are host tensors of the step's
        tokens, their positions and their request slots.  1Cat hashes from a
        host token history the same way (``EngramTokenHistory``); here the
        device ``history`` is still written, from the host row, so extend and
        verify keep reading what they always did.  Returns host hash ids.
        """
        n = self.max_ngram_size
        history = self.history_host[slots]
        window, hash_ids = self._decode_hash_numpy(
            tokens.numpy(), positions.numpy(), history.numpy()
        )
        hash_ids, window = torch.from_numpy(hash_ids), torch.from_numpy(window)
        if self._numpy_hash_checks > 0:
            # The first calls prove the NumPy hash is the torch hash it replaces.
            self._numpy_hash_checks -= 1
            want_ids, want_window = self._torch_hash_ids(
                tokens, positions, MODE_DECODE, history, tokens.shape[0], 1, None, None, keep_host=True
            )
            if not (torch.equal(hash_ids, want_ids) and torch.equal(window, want_window.to(window.dtype))):
                raise RuntimeError("the NumPy engram decode hash differs from the torch hash")
        row = window[:, : n - 1].flip(-1).to(torch.int32)
        self.history_host[slots] = row
        # Only the host copy is written: every Gaudi reader uses it while it exists, and a writer that does not
        # keep it brings the device copy up to date first (``sync_device_history``).  Writing the device row here
        # was a host-to-device copy, which joins the eager pipeline, every decode step (SERVING_PERFORMANCE.md 398).
        self._device_history_stale = True
        return hash_ids

    def sync_device_history(self) -> None:
        """Make the device ``history`` equal the host copy, before a writer that bypasses the host copy runs."""
        if self.history_host is not None and self._device_history_stale:
            self.history.copy_(self.history_host.to(self.history.device))
            self._device_history_stale = False

    def _decode_hash_numpy(
        self, tokens: np.ndarray, positions: np.ndarray, history: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        """``_torch_hash_ids`` + ``compute_engram_hash_ids`` for one decode step, in NumPy.

        The torch form is ~50 host ops on a handful of elements, ~2 ms of a decode step on Gaudi
        (SERVING_PERFORMANCE.md 395); 1Cat hashes in NumPy (``deepseek_v41_engram.py``).  Same int64 wrap-around,
        same floor ``%``.  Returns the predecessor window [T, n] and the hash ids.
        """
        n = self.max_ngram_size
        if self._numpy_tables is None:
            self._numpy_tables = tuple(
                t.cpu().numpy().astype(np.int64)
                for t in (self.token_map, self.multipliers, self.primes, self.offsets)
            )
        token_map, multipliers, primes, offsets = self._numpy_tables
        window = np.concatenate(
            [tokens.astype(np.int64)[:, None], history.astype(np.int64)[:, ::-1]], axis=1
        )
        blocked = positions.astype(np.int64)[:, None] < np.arange(n)[None, :]
        if self.image_token_id is not None:
            window = np.where(window >= MM_PAD_SHIFT_VALUE, self.image_token_id, window)
            blocked = np.maximum.accumulate(
                (blocked | (window == self.image_token_id)).astype(np.int32), axis=1
            ).astype(bool)
        compressed = np.where(blocked, self.pad_id, token_map[window]).astype(np.int64)
        products = compressed[:, None, :] * multipliers
        rolling, hashes = products[..., 0], []
        for i in range(1, n):
            rolling = np.bitwise_xor(rolling, products[..., i])
            hashes.append(rolling[..., None] % primes[:, i - 1])
        return window, np.concatenate(hashes, axis=-1) + offsets

    def _torch_hash_ids(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        kmode: int,
        history: torch.Tensor,
        num_real: int,
        block: int,
        row: Optional[torch.Tensor],
        starts: Optional[torch.Tensor],
        keep_host: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Non-CUDA fallback of the hash kernel: predecessor table [T, n] and hash ids.
        ``history`` is already the per-request [bs, n - 1] rows of this batch."""
        n = self.max_ngram_size
        num_tokens = input_ids.shape[0]
        out_device = input_ids.device
        if _on_hpu():
            # The rolling products exceed int32 and Gaudi lazy mode casts Long to
            # Int in the op pipeline, so hash on the host and send the (bounded)
            # ids back to the device.
            device = torch.device("cpu")
            input_ids = input_ids.cpu()
            positions = positions.cpu()
            history = history.cpu()
            row = None if row is None else row.cpu()
            starts = None if starts is None else starts.cpu()
        else:
            device = out_device
        input_ids = input_ids.to(torch.int64)
        shifts = torch.arange(n, device=device)
        if kmode == MODE_DECODE:
            tokens = torch.cat(
                [input_ids.unsqueeze(-1), history.to(torch.int64).flip(-1)], dim=-1
            )
        else:
            t = torch.arange(num_real, device=device)
            if kmode == MODE_VERIFY:
                row = t // block
                offset = t - row * block
            else:
                offset = t - starts[row]
            # Predecessor at shift s of token t: an earlier token of the same run
            # when s <= offset, else history[row, -(s - offset)].
            from_batch = shifts.unsqueeze(0) <= offset.unsqueeze(-1)
            in_batch = input_ids[(t.unsqueeze(-1) - shifts).clamp_min(0)]
            hist_col = (n - 2 - (shifts.unsqueeze(0) - offset.unsqueeze(-1) - 1)).clamp(
                0, n - 2
            )
            # ``gather`` with int64 data fails to compile on Gaudi
            # (synStatus 26): the history holds token ids, so gather in int32
            # and widen afterwards.
            from_hist = history[row].gather(1, hist_col).to(torch.int64)
            tokens = torch.where(from_batch, in_batch, from_hist)
        if num_real < num_tokens:
            tokens = torch.cat([tokens, tokens.new_zeros(num_tokens - num_real, n)])
        positions = positions.to(torch.int64)
        blocked = positions.unsqueeze(-1) < shifts
        if num_real < num_tokens:
            blocked[num_real:] = True
        if self.image_token_id is not None:
            # Scheduler-provided history still carries the multimodal pad ids.
            tokens = tokens.masked_fill(
                tokens >= MM_PAD_SHIFT_VALUE, self.image_token_id
            )
            # Once a lookback hits an image, every older predecessor is PAD.
            blocked = (
                (blocked | (tokens == self.image_token_id))
                .to(torch.int32)
                .cummax(-1)
                .values.bool()
            )
        hash_ids = compute_engram_hash_ids(
            tokens,
            blocked,
            self.pad_id,
            *self._hash_tables(),
        )
        if _on_hpu():
            if keep_host:
                # The caller is about to look these ids up in a HOST-resident table.  Uploading
                # them first and reading them back is the round trip the lazy frontend refuses
                # ("ValidateSyncInputTensors tensor_data is empty", SERVING_PERFORMANCE.md 269/273),
                # so a caller that knows it needs them on the host can ask for them there.
                return hash_ids, tokens.to(out_device)
            return hash_ids.to(out_device), tokens.to(out_device)
        return hash_ids, tokens

    def commit_after_verify(
        self,
        verify_ids_2d: torch.Tensor,
        req_pool_indices: torch.Tensor,
        commit_lens: torch.Tensor,
    ) -> None:
        """Commit anchor + accepted drafts; the bonus is the next block's anchor."""
        assert self.history is not None, "EngramHasher.init_history was not called"
        # This writer does not keep the host copy, so the host decode path stops.
        self.sync_device_history()
        self.history_host = None
        if _cuda_kernels(self.history):
            engram_commit_history(
                self.history, verify_ids_2d, req_pool_indices, commit_lens
            )
            return
        n1 = self.max_ngram_size - 1
        req = req_pool_indices.to(torch.int64)
        window = torch.cat(
            [self.history[req], verify_ids_2d.to(self.history.dtype)], dim=1
        )
        cols = commit_lens.to(torch.int64).unsqueeze(-1) + torch.arange(
            n1, device=window.device
        )
        self.history[req] = window.gather(1, cols)


_THP_DIR = "/sys/kernel/mm/transparent_hugepage"


def _thp_mode(knob: str) -> str:
    """Active mode of a transparent_hugepage sysfs knob ("" if unreadable)."""
    try:
        with open(f"{_THP_DIR}/{knob}") as f:
            m = re.search(r"\[(\w+)\]", f.read())
        return m.group(1) if m else ""
    except OSError:
        return ""


def _huge_pages_backing(addr: int) -> tuple[int, int]:
    """(mapped_kB, huge_kB) of the VMA holding addr, from /proc/self/smaps.
    The only evidence that the kernel really handed out huge pages."""
    mapped = huge = 0
    inside = False
    try:
        with open("/proc/self/smaps") as f:
            for line in f:
                m = re.match(r"^([0-9a-f]+)-([0-9a-f]+) ", line)
                if m:
                    if inside:
                        break
                    inside = int(m.group(1), 16) <= addr < int(m.group(2), 16)
                elif inside:
                    key, _, rest = line.partition(":")
                    if key == "Rss":
                        mapped = int(rest.split()[0])
                    elif key in ("AnonHugePages", "ShmemPmdMapped", "FilePmdMapped"):
                        huge += int(rest.split()[0])
    except OSError:
        pass
    return mapped, huge


_page_cache_dropped = False


def drop_checkpoint_page_cache() -> tuple[int, int]:
    """posix_fadvise(DONTNEED) on the checkpoint files; returns (files, bytes)."""
    try:
        model_path = get_model().model_path
    except (ValueError, AttributeError):
        # No published runtime context (unit tests, offline tools): nothing to drop.
        return 0, 0
    files, nbytes = 0, 0
    for f in sorted(glob.glob(os.path.join(model_path, "*.safetensors"))):
        try:
            fd = os.open(f, os.O_RDONLY)
        except OSError:
            continue
        try:
            nbytes += os.fstat(fd).st_size
            os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
            files += 1
        finally:
            os.close(fd)
    return files, nbytes


def _drop_page_cache_once(reason: str) -> None:
    global _page_cache_dropped
    if _page_cache_dropped:
        return
    _page_cache_dropped = True
    files, nbytes = drop_checkpoint_page_cache()
    logger.info(
        "engram host table: dropped the page cache of %d checkpoint files (%.0f GiB) %s",
        files,
        nbytes / 2**30,
        reason,
    )


class _HostTable:
    """Host-memory backing for one engram table ('shared' or 'per_rank' layout).

    Lives for the whole process: the mapping, the memfd and the cudaHostRegister
    pin are never released because the table is read by every forward.
    """

    def __init__(self, layout: str, nbytes: int, name: str, group):
        if layout not in ("shared", "per_rank"):
            raise ValueError(
                f"Invalid SGLANG_DSV41_ENGRAM_HOST_TABLE_LAYOUT={layout!r}; expected "
                "'shared' or 'per_rank'"
            )
        self.layout = layout
        self.nbytes = nbytes
        self.group = group
        self.dirty = False
        if layout == "shared":
            self.fd = self._open_shared_fd(nbytes, name)
            self.mm = mmap.mmap(
                self.fd,
                nbytes,
                flags=mmap.MAP_SHARED,
                prot=mmap.PROT_READ | mmap.PROT_WRITE,
            )
        else:
            self.fd = None
            self.mm = mmap.mmap(
                -1,
                nbytes,
                flags=mmap.MAP_PRIVATE | mmap.MAP_ANONYMOUS,
                prot=mmap.PROT_READ | mmap.PROT_WRITE,
            )
        # Advisory before the first touch: pages are allocated huge at fault time.
        self.mm.madvise(mmap.MADV_HUGEPAGE)
        self.bytes = torch.frombuffer(self.mm, dtype=torch.uint8)
        if layout == "per_rank":
            # Cached checkpoint pages, left by a previous server or by the loader,
            # make the 512 MiB huge-page faults fall back, so empty them first.
            _drop_page_cache_once("before pre-faulting the per-rank shard")
            np.frombuffer(self.mm, dtype=np.uint8)[:: mmap.PAGESIZE] = 0
        if layout == "shared":
            # Every rank holds the fd before rank 0 continues; the /proc path only
            # resolves while rank 0 keeps its descriptor.
            group.barrier()
        # Pinning is a CUDA requirement: the table must be registered before the GPU can DMA from it.  On HPU the lazy
        # runtime reads host memory directly, so there is nothing to register and no CUDA runtime to ask
        # (SERVING_PERFORMANCE.md 575).
        if torch.cuda.is_available():
            err = torch.cuda.cudart().cudaHostRegister(self.bytes.data_ptr(), nbytes, 0)
            if int(err) != 0:
                raise RuntimeError(f"cudaHostRegister({nbytes} bytes) failed: {err}")

    def _open_shared_fd(self, nbytes: int, name: str) -> int:
        owner = None
        if self.group.rank_in_group == 0:
            fd = os.memfd_create(name, 0)
            os.ftruncate(fd, nbytes)
            owner = (os.getpid(), fd)
        pid, owner_fd = self.group.broadcast_object(owner, src=0)
        if self.group.rank_in_group == 0:
            return fd
        try:
            return os.open(f"/proc/{pid}/fd/{owner_fd}", os.O_RDWR)
        except OSError as e:
            raise RuntimeError(
                "engram host table: cannot open rank 0's memfd through /proc; the "
                "TP ranks must share a PID namespace"
            ) from e

    def _collapse(self, tries: int = 3) -> None:
        """Synchronously fold whatever is still on base pages into huge pages.
        Anonymous memory only; shmem obeys shmem_enabled and refuses."""
        MADV_COLLAPSE = 25  # Linux >= 6.1; not in Python's mmap module
        libc = ctypes.CDLL(None, use_errno=True)
        libc.madvise.argtypes = (ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int)
        for attempt in range(tries):
            rc = libc.madvise(
                ctypes.c_void_p(self.bytes.data_ptr()),
                ctypes.c_size_t(self.nbytes),
                MADV_COLLAPSE,
            )
            if rc == 0:
                return
            err = ctypes.get_errno()
            if (
                err != errno.EAGAIN or attempt == tries - 1
            ):  # EAGAIN is the only one worth retrying
                logger.info("engram host table: MADV_COLLAPSE errno %d", err)
                return
            time.sleep(1.0)

    def finish_load(self, label: str):
        if not self.dirty:
            return
        self.dirty = False
        if self.layout == "shared":
            self.group.barrier()
        mapped_kb, huge_kb = _huge_pages_backing(self.bytes.data_ptr())
        if self.layout == "per_rank" and huge_kb < mapped_kb * 0.98:
            # The loader's own reads refilled the page cache; empty it again so the
            # collapse can find contiguous memory.
            drop_checkpoint_page_cache()
            self._collapse()
            mapped_kb, huge_kb = _huge_pages_backing(self.bytes.data_ptr())
        pct = 100.0 * huge_kb / mapped_kb if mapped_kb else 0.0
        msg = (
            f"engram host table {label}: layout={self.layout}, "
            f"{mapped_kb / 2**10:.0f} MiB resident, {huge_kb / 2**10:.0f} MiB in huge pages "
            f"({pct:.0f}%)"
        )
        if huge_kb == 0:
            knob = "shmem_enabled" if self.layout == "shared" else "enabled"
            logger.warning(
                "%s. No huge pages: expect ~10x slower lookups (one TLB miss per row); "
                "transparent_hugepage/%s is '%s'",
                msg,
                knob,
                _thp_mode(knob) or "unreadable",
            )
        else:
            logger.info(msg)


class EngramEmbedding(nn.Module):
    """One layer's fp8 hash table with e8m0 block scales, dequantized on lookup.

    Rows are sharded over the TP group in device memory; with
    SGLANG_ENABLE_DSV41_ENGRAM_HOST_TABLE they live in host memory instead, as
    one shared copy or one shard per rank (see _HostTable). Loading is sharded
    in every layout: a rank writes only its own row range.
    """

    def __init__(self, num_embeddings: int, dim: int, layer_id: int):
        super().__init__()
        self.dim = dim
        # Under DP attention each rank looks up only its own requests' rows.  A row-sharded table would make every
        # lookup a collective that idle ranks never join; the table service is one shared mapping per host, so each
        # rank maps all of it at no memory cost and the lookup is local.
        replicated = bool(envs.SGLANG_HPU_DSV41_ENGRAM_SERVICE.get()) and get_parallel().attn_dp_size > 1
        self.tp_size = 1 if replicated else get_parallel().tp_size
        tp_rank = 0 if replicated else get_parallel().tp_rank
        self.row_start = num_embeddings * tp_rank // self.tp_size
        row_end = num_embeddings * (tp_rank + 1) // self.tp_size
        self.rows = row_end - self.row_start
        self.host_table: Optional[_HostTable] = None
        self.service_table = None
        self._numpy_rows = None
        self._numpy_rows_checks = 3
        if envs.SGLANG_ENABLE_DSV41_ENGRAM_HOST_TABLE.get():
            self._init_host_table(num_embeddings, dim, layer_id)
        elif envs.SGLANG_HPU_DSV41_ENGRAM_SERVICE.get():
            self._init_service_table(num_embeddings, dim, layer_id)
        else:
            # Gaudi has no FP8 device support: the e8m0 scale dtype is rejected
            # and fp8 gathers fail to compile, so the tables stay in host
            # memory (as in the reference deployment) and the lookup gathers
            # through the torch fallback.
            table_device = "cpu" if _on_hpu() else None
            self.weight = nn.Parameter(
                torch.empty(
                    self.rows, dim, dtype=torch.float8_e4m3fn, device=table_device
                ),
                requires_grad=False,
            )
            self.scale = nn.Parameter(
                torch.empty(
                    self.rows,
                    dim // FP8_BLOCK_SIZE,
                    dtype=torch.float8_e8m0fnu,
                    device=table_device,
                ),
                requires_grad=False,
            )
        self.weight.weight_loader = self._load_rows
        self.scale.weight_loader = self._load_rows
    def _init_host_table(self, num_embeddings: int, dim: int, layer_id: int):
        layout = envs.SGLANG_DSV41_ENGRAM_HOST_TABLE_LAYOUT.get()
        n = num_embeddings if layout == "shared" else self.rows
        w_bytes = n * dim
        s_bytes = n * (dim // FP8_BLOCK_SIZE)
        self.host_table = _HostTable(
            layout,
            max(1, w_bytes + s_bytes),  # mmap requires storage even for an empty shard.
            f"sglang_engram_{layer_id}",
            get_parallel().tp_group,
        )
        raw = self.host_table.bytes[: w_bytes + s_bytes]
        weight = raw[:w_bytes].view(torch.float8_e4m3fn).view(n, dim)
        scale = raw[w_bytes:].view(torch.float8_e8m0fnu).view(n, dim // FP8_BLOCK_SIZE)
        self.weight = nn.Parameter(weight, requires_grad=False)
        self.scale = nn.Parameter(scale, requires_grad=False)

    def _init_service_table(self, num_embeddings: int, dim: int, layer_id: int):
        """This rank's rows as read-only views of the engram table service's memfd (``hardware_backend/hpu/dsv4/
        engram_service.py``): resident once per host, shared by every rank and the device producer, no copy at boot."""
        import warnings

        from sglang.srt.hardware_backend.hpu.dsv4 import engram_service

        table = engram_service.open_table(envs.SGLANG_HPU_DSV41_ENGRAM_SERVICE.get(), layer_id)
        if table.rows != num_embeddings or table.dim != dim:
            raise RuntimeError(
                f"engram service layer {layer_id} holds {table.rows} x {table.dim}, the model wants {num_embeddings} x {dim}"
            )
        self._service_map = mmap.mmap(table.fd, table.total_bytes, flags=mmap.MAP_SHARED, prot=mmap.PROT_READ)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")  # a read-only buffer: nothing here writes it
            raw = torch.frombuffer(self._service_map, dtype=torch.uint8)
        rows = slice(self.row_start, self.row_start + self.rows)
        weight = raw[: table.weight_bytes].view(torch.float8_e4m3fn).view(num_embeddings, dim)[rows]
        scale = (
            raw[table.scale_offset : table.scale_offset + table.scale_bytes]
            .view(torch.float8_e8m0fnu)
            .view(num_embeddings, dim // FP8_BLOCK_SIZE)[rows]
        )
        self.weight = nn.Parameter(weight, requires_grad=False)
        self.scale = nn.Parameter(scale, requires_grad=False)
        self.service_table = table
        logger.info(
            "engram layer %d: rows %d..%d mapped from the engram table service (%s)",
            layer_id, self.row_start, self.row_start + self.rows, table.path,
        )

    @property
    def _shared(self) -> bool:
        return self.host_table is not None and self.host_table.layout == "shared"

    def _load_rows(self, param: nn.Parameter, loaded_weight: torch.Tensor):
        if self.service_table is not None:
            raise RuntimeError("the engram table service holds the table; a loader must not write it")
        rows = slice(self.row_start, self.row_start + self.rows)
        if self._shared:
            param.data[rows].copy_(loaded_weight[rows])
        else:
            param.data.copy_(loaded_weight[rows])
        if self.host_table is not None:
            self.host_table.dirty = True

    def finish_load(self, label: str):
        """Collective in the shared layout: every rank calls it after loading."""
        if self.host_table is not None:
            self.host_table.finish_load(label)

    def forward(
        self,
        indices: torch.Tensor,
        forward_batch: Optional[ForwardBatch] = None,
        *,
        cp_all_tokens: bool = False,
    ) -> torch.Tensor:
        if self._shared:
            if indices.shape[0] == 0:
                return self._empty(indices)
            out = self._empty(indices)
            engram_gather(
                self.weight.data_ptr(),
                self.scale.data_ptr(),
                indices.reshape(-1),
                out.view(-1, self.dim),
                self.dim,
                FP8_BLOCK_SIZE,
            )
            return out
        if cp_all_tokens and self.tp_size > 1:
            # Prefill CP: gather the hash ids over the CP group first so every
            # TP rank looks up the same indices, then keep this rank's slice.
            parallel = get_parallel()
            local_rows = indices.shape[0]
            all_indices = indices.new_empty(
                (parallel.attn_cp_size * local_rows, *indices.shape[1:])
            )
            attn_cp_all_gather_into_tensor(all_indices, indices.contiguous())
            start = parallel.attn_cp_rank * local_rows
            return self._lookup(all_indices)[start : start + local_rows]
        if self.tp_size > 1 and get_parallel().attn_dp_size > 1:
            return self._dp_sharded_lookup(indices, forward_batch)
        return self._lookup(indices)

    def _lookup(self, indices: torch.Tensor) -> torch.Tensor:
        """Lookup when every TP rank holds the same indices: the device and
        per-rank host shards zero unowned rows and the all-reduce reassembles."""
        if indices.shape[0] == 0:
            return self._empty(indices)
        # The gather above ends in a host-to-device transfer (the table is in host
        # memory, see ``_owned_rows_torch``), and the transferred tensor is what the
        # collective below validates as a launch input.  Under the lazy frontend a
        # transfer enqueued while a collective is in flight is deferred onto the
        # accumulation pool and later run with a destination whose ``Data`` has no
        # storage, which is the launch that fails - the same shape as the cast at
        # ``layernorm.py:854`` (``dsv4/STEP_LATENCY_NOTES.md`` 6.71).  Finishing the
        # graph here means the collective sees a tensor that already owns its
        # storage.
        flush_lazy_graph("engram-lookup")
        values = self._owned_rows(indices)
        if self.tp_size > 1:
            values = tensor_model_parallel_all_reduce(values)
        return values

    def host_rows(self, indices: torch.Tensor) -> Optional[torch.Tensor]:
        """This rank's rows for host ``indices``, left on the host; None unless the table is the per-rank host shard."""
        if (
            self.host_table is not None
            or self.weight.device.type != "cpu"
            or get_parallel().attn_dp_size > 1
        ):
            return None
        if self.rows == 0:
            return torch.zeros(*indices.shape, self.dim, dtype=torch.bfloat16)
        if indices.device.type == "cpu":
            rows = self._owned_rows_numpy(indices)
            if self._numpy_rows_checks > 0:
                # The first calls prove the NumPy gather is the torch gather it replaces.
                self._numpy_rows_checks -= 1
                if not torch.equal(rows, self._owned_rows_torch(indices)):
                    raise RuntimeError("the NumPy engram row gather differs from the torch gather")
            return rows
        return self._owned_rows_torch(indices)

    def _owned_rows_numpy(self, indices: torch.Tensor) -> torch.Tensor:
        """``_owned_rows_torch`` for host indices on the host table, in NumPy.

        The torch form is ~10 host ops on one token's 24 x 256 values per layer, ~0.2 ms each on the decode step's
        critical path (SERVING_PERFORMANCE.md 414).  The FP8 payload and the E8M0 scales decode through 256-entry
        tables built from torch's own conversion, so the FP32 product and its BF16 rounding are the torch result.
        """
        if self._numpy_rows is None:
            codes = torch.arange(256, dtype=torch.uint8)
            self._numpy_rows = (
                self.weight.detach().view(torch.uint8).numpy(),
                self.scale.detach().view(torch.uint8).numpy(),
                codes.view(torch.float8_e4m3fn).float().numpy(),
                codes.view(torch.float8_e8m0fnu).float().numpy(),
            )
        weight, scale, payload, exponent = self._numpy_rows
        local = indices.numpy().astype(np.int64) - self.row_start
        owned = (local >= 0) & (local < self.rows)
        local = np.where(owned, local, 0)
        values = payload[weight[local]].reshape(*local.shape, -1, FP8_BLOCK_SIZE)
        values = (values * exponent[scale[local]][..., None]).reshape(*local.shape, self.dim)
        values[~owned] = 0
        return torch.from_numpy(values).to(torch.bfloat16)

    def _empty(self, indices: torch.Tensor) -> torch.Tensor:
        return torch.empty(
            *indices.shape, self.dim, dtype=torch.bfloat16, device=indices.device
        )

    def _owned_rows(self, indices: torch.Tensor) -> torch.Tensor:
        """Rows of `indices` this rank's shard holds, zero for the rest."""
        if self.rows == 0:
            return self._empty(indices).zero_()
        if self.host_table is None and not _cuda_kernels(indices):
            return self._owned_rows_torch(indices)
        out = self._empty(indices)
        engram_gather(
            self.weight.data_ptr(),
            self.scale.data_ptr(),
            indices.reshape(-1),
            out.view(-1, self.dim),
            self.dim,
            FP8_BLOCK_SIZE,
            row_lo=self.row_start,
            row_hi=self.row_start + self.rows,
        )
        return out

    def _owned_rows_torch(self, indices: torch.Tensor) -> torch.Tensor:
        """Dequantizing gather through plain torch.

        The table is not always on the accelerator (Gaudi keeps it in host
        memory, see ``__init__``), so the ids travel to the table's device and
        the gathered rows come back to the caller's.
        """
        table_device = self.weight.device
        local = indices.to(table_device) - self.row_start
        owned = (local >= 0) & (local < self.rows)
        local = local.masked_fill(~owned, 0)
        rows = self.weight[local].float().unflatten(-1, (-1, FP8_BLOCK_SIZE))
        values = (rows * self.scale[local].float().unsqueeze(-1)).flatten(-2)
        values = values.to(torch.bfloat16).masked_fill(~owned.unsqueeze(-1), 0)
        return values.to(indices.device)

    def _dp_sharded_lookup(
        self, indices: torch.Tensor, forward_batch: Optional[ForwardBatch]
    ) -> torch.Tensor:
        """Gather DP ranks' indices before looking up TP-sharded rows."""
        assert forward_batch is not None, "the DP engram lookup needs the batch"
        rows = get_global_dp_buffer_len()
        ids_global = torch.empty(
            (rows, *indices.shape[1:]), dtype=indices.dtype, device=indices.device
        )
        # The MAX_LEN gather may zero its local input in place, hence the clone.
        dp_gather_replicate(ids_global, indices.clone(), forward_batch)
        if rows == 0:
            return self._empty(indices)
        flush_lazy_graph("engram-dp-lookup")
        values = self._owned_rows(ids_global).view(rows, -1)
        local = torch.empty(
            (indices.shape[0], values.shape[1]),
            dtype=values.dtype,
            device=values.device,
        )
        padding = forward_batch.dp_padding_mode
        if (
            padding is not None
            and padding.is_max_len()
            and self.tp_size == get_parallel().attn_dp_size
            and rows == self.tp_size * local.shape[0]
        ) or is_dp_gatherv_active():
            dp_reduce_scatter_tensor(local, values)
        else:
            dp_scatter(local, tensor_model_parallel_all_reduce(values), forward_batch)
        return local.view(*indices.shape, self.dim)


def engram_gate(
    x: torch.Tensor,
    kv: torch.Tensor,
    q_weight: torch.Tensor,
    k_weight: torch.Tensor,
    eps: float,
    clamp_value: float,
) -> torch.Tensor:
    """x [T, hc_mult, dim]; kv [T, (hc_mult + 1) * dim] holds one key per hc copy
    followed by the shared value. Adds the gated value to every copy."""
    if (
        _cuda_kernels(x)
        and x.ndim == 3
        and kv.shape == (x.shape[0], (x.shape[1] + 1) * x.shape[2])
        and x.dtype == kv.dtype
        and x.dtype in (torch.bfloat16, torch.float32)
        and q_weight.dtype in (torch.bfloat16, torch.float32)
        and k_weight.dtype in (torch.bfloat16, torch.float32)
        and all(t.is_contiguous() for t in (x, kv, q_weight, k_weight))
    ):
        return fused_engram_gate(x, kv, q_weight, k_weight, eps, clamp_value)
    hc_mult, dim = x.shape[-2:]
    key, value = kv.split([hc_mult * dim, dim], dim=-1)
    key = key.float().unflatten(-1, (hc_mult, dim))
    weight = q_weight.float() * k_weight.float()
    h = x.float()
    # Normalized per (token, hc copy) over dim, not jointly over the copies.
    rstd = torch.rsqrt(h.square().mean(-1) + eps) * torch.rsqrt(
        key.square().mean(-1) + eps
    )
    dot = (h * weight * key).sum(-1) * rstd * dim**-0.5
    # Signed square root before the sigmoid, matching the training kernel.
    gate = torch.sigmoid(torch.copysign(dot.abs().clamp_min(clamp_value).sqrt(), dot))
    return (h + gate.unsqueeze(-1) * value.float().unsqueeze(-2)).to(x.dtype)


class Engram(nn.Module):
    def __init__(
        self,
        config,
        layer_id: int,
        layout: EngramLayout,
        quant_config: Optional[QuantizationConfig] = None,
        prefix: str = "",
    ):
        super().__init__()
        self.layer_hash_index = layout.layer_ids.index(layer_id)
        self.eps = config.rms_norm_eps
        self.clamp_value = 1e-6
        dim, hc_mult = config.hidden_size, config.hc_mult
        self.embed = EngramEmbedding(
            layout.num_embeddings[self.layer_hash_index], layout.head_dim, layer_id
        )
        n_hash_cols = (layout.max_ngram_size - 1) * layout.n_heads
        self.wkv = ReplicatedLinear(
            n_hash_cols * layout.head_dim,
            dim * (hc_mult + 1),
            bias=False,
            quant_config=quant_config,
            prefix=add_prefix("wkv", prefix),
        )
        self.q_weight = nn.Parameter(torch.ones(hc_mult, dim), requires_grad=False)
        self.k_weight = nn.Parameter(torch.ones(hc_mult, dim), requires_grad=False)

    def forward(
        self,
        x: torch.Tensor,
        hash_ids: torch.Tensor,
        forward_batch: Optional[ForwardBatch] = None,
        *,
        cp_all_tokens: bool = False,
        emb: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """x [T, hc_mult, dim]; hash_ids [T, n_hash_cols] for this layer.

        ``emb`` short-circuits the lookup with an already-gathered result. The
        gather is host-bound on Gaudi (the fp8/e8m0 table lives in host memory,
        see ``EngramEmbedding``), so a decode step computes it outside the
        captured layer loop and passes it in here; ``hash_ids`` is then unused.
        """
        # The lookup runs first even for an idle DP-attention batch: under DP
        # attention it is a collective every rank has to join.
        if emb is None:
            emb = self.embed(hash_ids, forward_batch, cp_all_tokens=cp_all_tokens)
        # TEMPORARY DIAGNOSTIC - remove once the empty tensor is identified.
        #
        # The failing check (hpu_lazy_tensors.cpp:949) is literally about an empty
        # tensor reaching a launch input stack, and the guard below tests only ``x``.
        # Whether ``emb`` can be empty while ``x`` is not is the question, so both are
        # reported.
        # The diagnostic that stood here printed twice per layer per step with flush=True, i.e. ~40
        # flushes per decoded token, and its question is answered: the empty-tensor condition it was
        # hunting is the lazy-frontend engram drain (SERVING_PERFORMANCE.md 269).  Gated rather than
        # deleted so it can be turned back on without a code change.
        if x.shape[0] == 0:
            # Nothing to gate, and the MXFP8 quantize behind wkv rejects an
            # empty M.
            return x
        # The graph below is the one that fails with Empty tensor optional at scope
        # engram/wkv, and the two errors are one condition: both
        # ValidateSyncInputTensors and this check test d->tensor_data.has_value(),
        # i.e. whether the launch input has storage at all (hpu_lazy_tensors.cpp:857
        # and :949).  ``emb`` reaches here from a host gather that ends in a
        # host-to-device transfer (``_owned_rows_torch``, the table is in host memory,
        # see EngramEmbedding), and under the lazy frontend a transfer enqueued while a
        # collective is in flight is deferred onto the accumulation pool and run later
        # with a destination that has no storage - which is what the wait reports
        # (``dsv4/STEP_LATENCY_NOTES.md`` 6.63, 6.71, 6.78).  Finishing the graph here
        # means the linear is lowered against storage that already exists.
        flush_lazy_graph("engram-wkv")
        kv, _ = self.wkv(emb.flatten(-2))
        return engram_gate(
            x, kv, self.q_weight, self.k_weight, self.eps, self.clamp_value
        )
