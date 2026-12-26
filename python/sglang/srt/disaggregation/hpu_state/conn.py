"""Prefill/decode handover of the Gaudi DeepSeek-V4.1 attention state through host shared memory.

The Gaudi DSV4.1 backend keeps one request's attention state in its own buffers (``Dsv41SharedState`` and the layer
orchestrators' rings, ``hardware_backend/hpu/dsv4/state.request_state_tensors``), not in SGLang's paged KV pool, so
none of the pool transfer engines carry it.  Here each prefill rank, after the request's last chunk, writes its stage's
state and the request's metadata row to ``SGLANG_HPU_PD_STATE_DIR`` (one file per bootstrap room, PP rank and TP
rank); the decode rank with the same (PP, TP) position reads it back.  Both sides run the same TP x PP layout.

The decode stage holds one request's state, so a receiver imports only when its stage has nothing in flight; the PP
decode loop then admits the request once every stage has imported it (``poll_and_all_reduce_pp``).
"""

from __future__ import annotations

import ctypes
import logging
import os
import time
from typing import List, Optional

import numpy as np
import numpy.typing as npt
import torch

from sglang.srt.disaggregation.base.conn import (
    BaseKVManager,
    BaseKVReceiver,
    BaseKVSender,
    KVArgs,
    KVPoll,
    KVTransferMetric,
)
from sglang.srt.disaggregation.utils import DisaggregationMode
from sglang.srt.environ import envs
from sglang.srt.server_args import ServerArgs

logger = logging.getLogger(__name__)


def _state_dir() -> str:
    path = envs.SGLANG_HPU_PD_STATE_DIR.get()
    os.makedirs(path, exist_ok=True)
    return path


def _attention_backend(manager: "HpuStateKVManager"):
    scheduler = manager.scheduler
    if scheduler is None:
        raise RuntimeError("the hpu_state KV manager was not given its scheduler")
    return scheduler.tp_worker.model_runner.attn_backend


class HpuStateKVManager(BaseKVManager):
    def __init__(
        self,
        args: KVArgs,
        disaggregation_mode: DisaggregationMode,
        server_args: ServerArgs,
        is_mla_backend: Optional[bool] = False,
    ):
        super().__init__(args, disaggregation_mode, server_args, is_mla_backend)
        self.kv_args = args
        self.disaggregation_mode = disaggregation_mode
        # Set by the prefill / decode queue right after construction (``prefill.py`` / ``decode.py``).
        self.scheduler = None
        self.req_to_decode_prefix_len = {}
        self._purge_stale()

    def _purge_stale(self) -> None:
        """Remove this rank's handover files older than ``SGLANG_HPU_PD_STATE_TTL`` seconds (a crashed peer's)."""
        directory, ttl = _state_dir(), envs.SGLANG_HPU_PD_STATE_TTL.get()
        suffix = f"-pp{self.kv_args.pp_rank}-tp{self.kv_args.engine_rank}.pt"
        now = time.time()
        for name in os.listdir(directory):
            path = os.path.join(directory, name)
            if not name.endswith((suffix, suffix + ".tmp")):
                continue
            # The other instance of the pair purges the same (PP, TP) names at its own startup: a file it removed
            # first is already what this purge wants.
            try:
                if now - os.path.getmtime(path) > ttl:
                    os.remove(path)
                    logger.info("hpu_state: removed stale handover %s", name)
            except FileNotFoundError:
                pass

    def discard(self, room: int) -> None:
        for path in (self.path(room), self.path(room) + ".tmp"):
            if os.path.exists(path):
                os.remove(path)

    def register_to_bootstrap(self):
        pass

    def path(self, room: int) -> str:
        return os.path.join(
            _state_dir(), f"room{room}-pp{self.kv_args.pp_rank}-tp{self.kv_args.engine_rank}.pt"
        )

    def aux_rows(self, index: int) -> List[bytes]:
        return [
            ctypes.string_at(ptr + index * item, item)
            for ptr, item in zip(self.kv_args.aux_data_ptrs, self.kv_args.aux_item_lens)
        ]

    def write_aux_rows(self, index: int, rows: List[bytes]) -> None:
        if len(rows) != len(self.kv_args.aux_data_ptrs):
            raise ValueError(f"metadata layout differs: {len(rows)} rows for {len(self.kv_args.aux_data_ptrs)} buffers")
        for ptr, item, row in zip(self.kv_args.aux_data_ptrs, self.kv_args.aux_item_lens, rows):
            if len(row) != item:
                raise ValueError(f"metadata row is {len(row)} bytes, the buffer holds {item}")
            ctypes.memmove(ptr + index * item, row, item)

    def stage_idle(self) -> bool:
        """A handover may be imported now: always with slots, else only with nothing in flight on this decode stage
        (its one request state is replaced)."""
        if not _attention_backend(self).holds_one_request():
            return True
        return self.scheduler._hpu_pp_admission_budget() == self.scheduler.max_running_requests


class HpuStateKVSender(BaseKVSender):
    def __init__(
        self,
        mgr: HpuStateKVManager,
        bootstrap_addr: str,
        bootstrap_room: int,
        dest_tp_ranks: List[int],
        pp_rank: int,
        req_has_disagg_prefill_dp_rank: bool = False,
    ):
        self.kv_mgr = mgr
        self.bootstrap_room = bootstrap_room
        self.aux_index: Optional[int] = None
        # The request's pool row and prompt length, set by ``send_kv_chunk`` before its last chunk is sent.
        self.req_pool_idx: Optional[int] = None
        self.length: Optional[int] = None
        self.last_chunk = False
        self.conclude_state: Optional[KVPoll] = None
        self.metric = KVTransferMetric()

    def init(self, num_kv_indices: int, aux_index: Optional[int] = None):
        self.aux_index = aux_index

    def should_send_kv_chunk(self, num_pages: int, last_chunk: bool) -> bool:
        self.last_chunk = last_chunk
        return last_chunk

    def send(
        self,
        kv_indices: npt.NDArray[np.int32],
        state_indices: Optional[List] = None,
        num_kv_tokens: Optional[int] = None,
    ):
        if not self.last_chunk:
            return
        start = time.perf_counter()
        state = _attention_backend(self.kv_mgr).export_request_state(self.req_pool_idx, self.length)
        payload = {"state": state, "aux": self.kv_mgr.aux_rows(self.aux_index)}
        path = self.kv_mgr.path(self.bootstrap_room)
        torch.save(payload, path + ".tmp")
        os.replace(path + ".tmp", path)
        self.metric.transfer_latency_s = time.perf_counter() - start
        self.metric.transfer_total_bytes = sum(v.numel() * v.element_size() for v in state.values())
        self.conclude_state = KVPoll.Success

    def poll(self) -> KVPoll:
        return self.conclude_state if self.conclude_state is not None else KVPoll.WaitingForInput

    def get_transfer_metric(self) -> KVTransferMetric:
        return self.metric

    def failure_exception(self):
        raise RuntimeError(f"hpu_state handover failed for room {self.bootstrap_room}")

    def abort(self):
        self.conclude_state = KVPoll.Failed


class HpuStateKVReceiver(BaseKVReceiver):
    def __init__(
        self,
        mgr: HpuStateKVManager,
        bootstrap_addr: str,
        bootstrap_room: Optional[int] = None,
    ):
        self.kv_mgr = mgr
        self.bootstrap_room = bootstrap_room
        self.aux_index: Optional[int] = None
        # The request's request-pool row (set by the decode queue) and its pages (``send_metadata``).
        self.req_pool_idx: Optional[int] = None
        self.pages = None
        self.abort_notified = False
        self.bootstrap_done = False
        self.has_sent_metadata = False
        self.require_staging = False
        self.conclude_state: Optional[KVPoll] = None

    def init(self, prefill_dp_rank: int):
        self.bootstrap_done = True

    def send_metadata(
        self,
        kv_indices,
        aux_index: Optional[int] = None,
        state_indices: Optional[List] = None,
        decode_prefix_len: Optional[int] = None,
        destination=None,
    ):
        self.aux_index = aux_index
        self.pages = [int(page) for page in kv_indices]
        self.has_sent_metadata = True

    def poll(self) -> KVPoll:
        if self.conclude_state is not None:
            return self.conclude_state
        if not self.bootstrap_done:
            return KVPoll.Bootstrapping
        if not self.has_sent_metadata:
            return KVPoll.WaitingForInput
        path = self.kv_mgr.path(self.bootstrap_room)
        if not os.path.exists(path) or not self.kv_mgr.stage_idle():
            return KVPoll.Transferring
        start = time.perf_counter()
        payload = torch.load(path, weights_only=True)
        _attention_backend(self.kv_mgr).import_request_state(payload["state"], self.req_pool_idx, self.pages)
        self.kv_mgr.write_aux_rows(self.aux_index, payload["aux"])
        os.remove(path)
        logger.info(
            "hpu_state: room %s imported on pp%d tp%d in %.2f s",
            self.bootstrap_room, self.kv_mgr.kv_args.pp_rank, self.kv_mgr.kv_args.engine_rank,
            time.perf_counter() - start,
        )
        self.conclude_state = KVPoll.Success
        return self.conclude_state

    def failure_exception(self):
        raise RuntimeError(f"hpu_state handover failed for room {self.bootstrap_room}")

    def abort(self):
        self.conclude_state = KVPoll.Failed
        self.abort_notified = True
        self.kv_mgr.discard(self.bootstrap_room)

    def clear(self):
        pass


class HpuStateBootstrapServer:
    """The prefill side starts a bootstrap server; this handover needs no handshake (both sides know the room)."""

    def __init__(self, host: str, port: int):
        self.host, self.port = host, port

    def close(self):
        pass
