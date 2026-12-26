"""Per-component wall time of a Gaudi Qwen4 prefill chunk (SGLANG_HPU_QWEN4_PREFILL_PROFILE=1).

Every timed call synchronizes the card before and after, so the totals are device time plus host launch time of that
component, serialized: the sum is slower than an unprofiled chunk, but the shares say where the chunk goes."""

import collections
import logging
import os
import time

import torch

logger = logging.getLogger(__name__)

ENABLED = os.environ.get("SGLANG_HPU_QWEN4_PREFILL_PROFILE") == "1"
_active = False
_totals = collections.defaultdict(float)
_counts = collections.defaultdict(int)
_stack = []


def _sync():
    torch.hpu.synchronize()


def wrap(obj, attr, label):
    fn = getattr(obj, attr)

    def timed(*args, **kwargs):
        if not _active:
            return fn(*args, **kwargs)
        _sync()
        start = time.perf_counter()
        _stack.append(label)
        try:
            return fn(*args, **kwargs)
        finally:
            _sync()
            elapsed = time.perf_counter() - start
            _stack.pop()
            _totals[label] += elapsed
            _counts[label] += 1
            # Exclusive time: take this call out of the enclosing component.
            if _stack:
                _totals[_stack[-1]] -= elapsed

    setattr(obj, attr, timed)


def install(model):
    """Times the prefill path's pieces: the compiled token-wise parts of each layer and the sequence-reading parts
    between them (wrappers outside any compiled graph only: one inside would break the graph)."""
    from sglang.srt.models.qwen4_exp import Qwen4ExpAttentionDecoderLayer, Qwen4ExpLinearDecoderLayer

    for layer in model.layers:
        kind = "gdn" if isinstance(layer, Qwen4ExpLinearDecoderLayer) else "qsa"
        wrap(layer, "hpu_prefill_project", f"{kind}.project")
        wrap(layer, "hpu_prefill_output", f"{kind}.output+moe")
        if isinstance(layer, Qwen4ExpLinearDecoderLayer):
            wrap(layer.linear_attn.attn, "forward", "gdn.core")
        elif isinstance(layer, Qwen4ExpAttentionDecoderLayer):
            wrap(layer.indexer, "hpu_prefill_update", "qsa.indexer")
            wrap(layer.attn, "forward", "qsa.select+attn")
        if layer.ple is not None:
            wrap(layer.ple, "forward", "ple")
    wrap(model, "_prepare_ple", "ple.prepare")
    wrap(model, "hpu_final_mix", "final_mix")
    logger.info("Qwen4 prefill profile installed")


def begin():
    global _active
    _sync()
    _active = True
    _totals.clear()
    _counts.clear()
    return time.perf_counter()


def end(start, tokens):
    global _active
    _sync()
    total = time.perf_counter() - start
    _active = False
    accounted = sum(_totals.values())
    parts = sorted(_totals.items(), key=lambda kv: -kv[1])
    line = ", ".join(f"{k} {v * 1000:.0f}ms/{_counts[k]}" for k, v in parts)
    logger.info(
        f"prefill profile: {tokens} tokens {total * 1000:.0f} ms ({tokens / total:.0f} tok/s); "
        f"unaccounted {(total - accounted) * 1000:.0f} ms; {line}"
    )
