"""Mirror the running model's native-op calls to a TensorSim server.

``dsv4/ops.py`` funnels every native operator through
``sglang.srt.hardware_backend.hpu.native.op(name)``, and it resolves that at call
time, so one patch covers the whole native surface. With the mirror installed a
served step is *reported*, not predicted: the graph TensorSim prices is the graph
the runtime actually issued.

Usage::

    from sglang.srt.hardware_backend.hpu.dsv4 import hook

    with hook.mirror("http://127.0.0.1:8765", setup="dsv41-8x-gaudi2") as mirror:
        ...              # run the server as usual
        print(mirror.step())

The mirror is deliberately fail-open: a simulator that is down, slow, or
unhappy must never take the model with it, so every instrumentation step is
wrapped and a failure disables the mirror instead of raising.
"""

from __future__ import annotations

import os
import threading

from sglang.srt.hardware_backend.hpu.dsv4.sim_client import DEFAULT_URL, SimClient

# Native op names that are attention rather than GEMM. Everything else is priced
# as GEMM work, which matches how the step's time is billed.
_ATTENTION_MARKERS = ("_mla", "attn", "sparse_attn")

# Names that move no floating point work worth modelling.
_MEMORY_MARKERS = ("copy", "pack", "unpack", "write", "layout")


def classify(name: str) -> str:
    """The op class TensorSim should price `name` as."""
    lowered = name.lower()
    if any(marker in lowered for marker in _ATTENTION_MARKERS):
        return "attention"
    if any(marker in lowered for marker in _MEMORY_MARKERS):
        return "elementwise"
    return "gemm"


def _tensor_facts(args, kwargs) -> tuple[int, str | None]:
    """Total bytes and dtype of the tensor arguments, without importing torch
    until there is a tensor to look at."""
    total = 0
    dtype = None
    for value in list(args) + list(kwargs.values()):
        numel = getattr(value, "numel", None)
        if numel is None:
            continue
        try:
            total += int(value.numel()) * int(value.element_size())
        except Exception:  # noqa: BLE001 - a non-tensor with numel() is not worth failing over
            continue
        if dtype is None and getattr(value, "dtype", None) is not None:
            dtype = str(value.dtype).replace("torch.", "")
    return total, dtype


class Mirror:
    """Records native-op calls and streams them to a TensorSim server."""

    def __init__(
        self,
        url: str = DEFAULT_URL,
        *,
        setup: str | None = None,
        flush_every: int = 1024,
        op_overhead_ns: int = 0,
        client: SimClient | None = None,
    ) -> None:
        self.client = client or SimClient(url)
        self.setup = setup
        self.flush_every = max(int(flush_every), 1)
        self.op_overhead_ns = int(op_overhead_ns)
        self._lock = threading.Lock()
        self._buffer: list[dict] = []
        self._original = None
        self._installed = False
        self._failed = False
        self.ops_recorded = 0
        self._rank: int | None = None

    # -- installation ------------------------------------------------------

    def install(self) -> "Mirror":
        """Patch ``native.op``. Idempotent."""
        if self._installed:
            return self
        from sglang.srt.hardware_backend.hpu import native

        self._native = native
        self._original = native.op
        real = self._original

        def patched(name: str):
            operation = real(name)
            return self._wrap(name, operation)

        native.op = patched
        self._installed = True
        if self.setup is not None:
            try:
                self.client.open(setup=self.setup, name="sglang-dsv41-mirror")
            except Exception:  # noqa: BLE001 - a missing server must not stop the model
                self._failed = True
        return self

    def uninstall(self) -> None:
        """Restore the original ``native.op``."""
        if self._installed and self._original is not None:
            self._native.op = self._original
        self._installed = False

    def __enter__(self) -> "Mirror":
        return self.install()

    def __exit__(self, *_exc) -> None:
        try:
            self.flush()
        finally:
            self.uninstall()

    # -- recording ---------------------------------------------------------

    def _rank_of(self) -> int:
        if self._rank is None:
            rank = os.environ.get("RANK") or os.environ.get("LOCAL_RANK")
            try:
                import torch.distributed as dist  # noqa: PLC0415

                if dist.is_available() and dist.is_initialized():
                    rank = dist.get_rank()
            except Exception:  # noqa: BLE001 - no distributed runtime, keep the env value
                pass
            self._rank = int(rank) if rank is not None else 0
        return self._rank

    def _wrap(self, name: str, operation):
        """Return a callable that reports the call and then makes it."""

        def call(*args, **kwargs):
            if not self._failed:
                try:
                    self._record(name, args, kwargs)
                except Exception:  # noqa: BLE001 - instrumentation is best effort
                    self._failed = True
            return operation(*args, **kwargs)

        call.__name__ = getattr(operation, "__name__", name)
        return call

    def _record(self, name: str, args, kwargs) -> None:
        nbytes, dtype = _tensor_facts(args, kwargs)
        record: dict = {
            "op": "compute",
            "rank": self._rank_of(),
            "op_class": classify(name),
            "flops": 0.0,
            "bytes": nbytes,
            "dtype": dtype or "bf16",
            "label": name,
        }
        if self.op_overhead_ns:
            record["fixed_ns"] = self.op_overhead_ns
        with self._lock:
            self._buffer.append(record)
            self.ops_recorded += 1
            full = len(self._buffer) >= self.flush_every
        if full:
            self.flush()

    # -- talking to the simulator -----------------------------------------

    def flush(self) -> int:
        """Send the buffered ops. Returns how many were sent."""
        with self._lock:
            batch, self._buffer = self._buffer, []
        if not batch or self._failed:
            return 0
        try:
            self.client.ops(batch)
        except Exception:  # noqa: BLE001 - keep serving even if the simulator is gone
            self._failed = True
            return 0
        return len(batch)

    def step(self) -> dict:
        """Flush, ask the simulator to price the step, and start a new one."""
        self.flush()
        return self.client.step()

    def reset(self) -> dict:
        """Forget everything recorded so far, on both sides."""
        with self._lock:
            self._buffer = []
        return self.client.reset()

    def close(self) -> None:
        """Flush, then tear down the session and the patch."""
        try:
            self.flush()
        finally:
            self.uninstall()
            self.client.close()

    def __repr__(self) -> str:
        return (
            f"Mirror({self.client.url!r}, setup={self.setup!r}, "
            f"ops={self.ops_recorded}, installed={self._installed})"
        )


def mirror(
    url: str = DEFAULT_URL,
    *,
    setup: str | None = None,
    flush_every: int = 1024,
    op_overhead_ns: int = 0,
) -> Mirror:
    """Build (but do not install) a mirror; use it as a context manager."""
    return Mirror(
        url,
        setup=setup,
        flush_every=flush_every,
        op_overhead_ns=op_overhead_ns,
    )
