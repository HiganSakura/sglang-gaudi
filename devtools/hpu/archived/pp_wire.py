"""Pure tensor PP wire transforms and bit-preserving C1 pipeline storage.

Ported from 1Cat-vLLM-Gaudi ``vllm_gaudi/ops/deepseek_v41_pp_wire.py`` (35 lines)
and ``vllm_gaudi/ops/deepseek_v41_pp.py`` (64 lines).  See
``docs/docs/hardware-platforms/gaudi-dsv4/PORT_1CAT.md``.

These are the two smallest modules in the port and among the most directly useful:
they define what actually crosses a pipeline-parallel stage boundary, which is the
question ``STEP_LATENCY_NOTES.md`` 6.367 leaves open.

The idea in both is the same and worth stating once: **a PP transfer must not convert
dtypes.**  A stage emits BF16 ``hidden_states`` and an FP32 ``pre_mix`` residual; HCCL
carries integers.  So ``encode_pp_wire`` packs the FP32 residual as four exact
byte-valued BF16 words per value — every wire element in [0, 255] — and
``decode_pre_mix`` reassembles the original bits.  Sending the float directly as BF16
would round it, and a rounded residual is silently wrong in a way that only shows up
many layers later.  ``verify_control.py``'s record wire uses the same trick for the same
reason.

``PackedC1Buffers`` goes one step further: it overlays the BF16 hidden states and the
FP32 pre-mix **on the same int32 packet**, so one transport carries both without a
conversion, and does so from a two-slot ring with generation ownership so a consumer
cannot observe a packet still being written.
"""

from __future__ import annotations

import torch

HIDDEN_SLOTS = 4
HIDDEN_WIDTH = 5120
HIDDEN_ELEMENTS = HIDDEN_SLOTS * HIDDEN_WIDTH
WIRE_ELEMENTS = HIDDEN_ELEMENTS + HIDDEN_SLOTS * 4


def encode_pp_wire(hidden: torch.Tensor, pre_mix: torch.Tensor) -> torch.Tensor:
    """Pack a stage's BF16 hidden states and FP32 pre-mix into one BF16 row."""
    if (
        hidden.dtype != torch.bfloat16
        or hidden.ndim != 3
        or hidden.shape[1:] != (HIDDEN_SLOTS, HIDDEN_WIDTH)
        or pre_mix.dtype != torch.float32
        or pre_mix.shape != hidden.shape[:2]
    ):
        raise ValueError("Invalid V4.1 PP stage output contract")
    bits = pre_mix.contiguous().view(torch.int32).to(torch.int64)
    lanes = torch.stack(tuple((bits >> shift) & 255 for shift in (0, 8, 16, 24)), -1)
    return torch.cat(
        (
            hidden.reshape(hidden.shape[0], HIDDEN_ELEMENTS),
            lanes.to(torch.bfloat16).reshape(hidden.shape[0], HIDDEN_SLOTS * 4),
        ),
        dim=1,
    )


def decode_pre_mix(wire: torch.Tensor) -> torch.Tensor:
    """Reconstruct the FP32 pre-mix bits from byte-valued BF16 lanes."""
    encoded = wire.to(torch.int32).reshape(-1, 4).to(torch.int64)
    multipliers = torch.tensor(
        [1, 1 << 8, 1 << 16, 1 << 24], dtype=torch.int64, device=wire.device
    )
    unsigned = (encoded * multipliers).sum(-1)
    signed = torch.where(unsigned >= (1 << 31), unsigned - (1 << 32), unsigned)
    return signed.to(torch.int32).view(torch.float32).reshape(wire.shape[0], HIDDEN_SLOTS)


def decode_pp_wire(wire: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Split a wire row back into ``(hidden_states, pre_mix)``."""
    if wire.dtype != torch.bfloat16 or wire.ndim != 2 or wire.shape[1] != WIRE_ELEMENTS:
        raise ValueError("Invalid V4.1 PP wire contract")
    hidden = wire[:, :HIDDEN_ELEMENTS].reshape(wire.shape[0], HIDDEN_SLOTS, HIDDEN_WIDTH)
    pre = decode_pre_mix(wire[:, HIDDEN_ELEMENTS:].reshape(wire.shape[0], HIDDEN_SLOTS, 4))
    return hidden, pre


class PackedC1Buffers:
    """Join BF16 residual and FP32 pre-mix without a dtype conversion.

    The caller completes the previous token before acquiring another packet.  HCCL
    transports int32 words; typed views retain the original bit patterns.

    Two slots with generation ownership: ``acquire`` refuses while a previous
    consumer is outstanding, and ``complete`` validates the generation so a stale
    packet cannot be published as current.
    """

    def __init__(self, device, *, native_copy: bool = False):
        self.native_copy = native_copy
        self.packets = tuple(
            torch.empty(10244, dtype=torch.int32, device=device) for _ in range(2)
        )
        self.hidden = tuple(packet[:10240].view(torch.bfloat16) for packet in self.packets)
        self.pre = tuple(packet[10240:].view(torch.float32) for packet in self.packets)
        self.values = tuple(
            {
                "hidden_states": hidden.view(1, HIDDEN_SLOTS, HIDDEN_WIDTH),
                "pre_mix": pre.view(1, HIDDEN_SLOTS),
            }
            for hidden, pre in zip(self.hidden, self.pre, strict=True)
        )
        self.generation = 0
        self.completed = [0, 0]
        self.owners = [0, 0]
        self.active: tuple[int, int] | None = None

    def acquire(self):
        if self.active is not None:
            raise RuntimeError("Previous C1 PP consumer has not completed")
        generation = self.generation + 1
        slot = (generation - 1) % 2
        if self.owners[slot] != self.completed[slot]:
            raise RuntimeError("C1 PP packet still belongs to an old consumer")
        self.generation = self.owners[slot] = generation
        self.active = (slot, generation)
        return self.packets[slot], self.values[slot]

    def pack(self, values) -> None:
        if self.active is None:
            raise RuntimeError("C1 PP packet was not acquired")
        hidden, pre = values["hidden_states"], values["pre_mix"]
        if hidden.shape != (1, HIDDEN_SLOTS, HIDDEN_WIDTH) or hidden.dtype != torch.bfloat16:
            raise ValueError("C1 PP hidden tensor contract changed")
        if pre.shape != (1, HIDDEN_SLOTS) or pre.dtype != torch.float32:
            raise ValueError("C1 PP pre-mix tensor contract changed")
        slot, _ = self.active
        if self.native_copy:
            # The original reaches a native bridge here
            # (``tp2_fused_ar_norm._resolve_runtime`` -> ``copy_c1_pipeline_tensors``),
            # which this tree does not have.  Named failure rather than a silent
            # switch to the copying path, because the whole point of the native
            # variant is that the copy does not round-trip through the host.
            raise NotImplementedError(
                "native C1 pipeline copy needs the tp2_fused_ar_norm bridge, which "
                "this tree does not have; see "
                "/opt/dsv41-fix-build-source/tools/communication/ and "
                "docs/docs/hardware-platforms/gaudi-dsv4/PORT_1CAT.md"
            )
        # A one-dimensional destination cannot inherit a producer's nontrivial
        # physical permutation.  HCCL sees the same linear storage as both views.
        self.hidden[slot].copy_(hidden.reshape(-1))
        self.pre[slot].copy_(pre.reshape(-1))

    def complete(self) -> None:
        # The worker calls this only after its existing completion record has reached
        # the host, or after a startup/prefill device synchronization.
        if self.active is not None:
            slot, generation = self.active
            if generation != self.owners[slot]:
                raise RuntimeError("Stale C1 PP packet generation")
            self.completed[slot] = generation
            self.active = None
