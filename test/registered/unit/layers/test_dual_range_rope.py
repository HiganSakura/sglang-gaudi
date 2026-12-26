"""Per-request native or YaRN rope: the stacked M-RoPE table (rotary_embedding/dual_range.py), the position offset
(ForwardBatch) and the admission choice with its cache namespace (managers/rope_window.py)."""

import sys
from types import SimpleNamespace

import pytest
import torch

from sglang.srt.layers.rotary_embedding import base, factory
from sglang.srt.layers.rotary_embedding.dual_range import (
    DualRangeMRotaryEmbedding,
    offset_mrope_positions,
)
from sglang.srt.layers.rotary_embedding.mrope import YaRNScalingMRotaryEmbedding
from sglang.srt.managers.rope_window import (
    UNBOUNDED_NATIVE_OUTPUT_ROOM,
    RopeWindow,
)
from sglang.srt.mem_cache.utils import storage_namespace_seed
from sglang.srt.model_executor.forward_batch_info import (
    ForwardMode,
    _offset_rope_ranges,
)
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

# Qwen3.8's attention rope at a small native window: head 256, a quarter of it rotary, theta 1e7, YaRN x4.
NATIVE = 2048
MROPE = {"mrope_section": [11, 11, 10], "mrope_interleaved": True}


@pytest.fixture(autouse=True)
def _cpu_rope(monkeypatch):
    monkeypatch.setattr(base, "_is_cpu", True)
    monkeypatch.setattr(base, "publish_role", lambda: None)
    monkeypatch.setattr(factory, "_ROPE_DICT", {})


def _rope(rope_scaling, max_position, dtype):
    return factory.get_rope(
        head_size=256,
        rotary_dim=256,
        max_position=max_position,
        base=10000000,
        is_neox_style=True,
        rope_scaling=rope_scaling,
        dtype=dtype,
        partial_rotary_factor=0.25,
    )


def _yarn_scaling():
    return dict(MROPE, rope_type="yarn", factor=4.0, original_max_position_embeddings=NATIVE)


@pytest.mark.parametrize("dtype", (torch.float32, torch.bfloat16))
def test_halves_equal_native_and_yarn_tables(dtype):
    """Native requests must get card 0's numerics exactly and YaRN requests the YaRN-only server's."""
    dual = _rope(_yarn_scaling(), 4 * NATIVE, dtype)
    assert isinstance(dual, DualRangeMRotaryEmbedding)
    native = _rope(dict(MROPE, rope_type="default"), NATIVE, dtype)
    yarn = YaRNScalingMRotaryEmbedding(
        256, 64, NATIVE, 10000000, True, 4.0, dtype, truncate=True, **MROPE
    )
    assert dual.yarn_position_offset == NATIVE
    assert dual.table_rows == NATIVE + yarn.cos_sin_cache.shape[0]
    assert torch.equal(dual.cos_sin_cache[:NATIVE], native.cos_sin_cache[:NATIVE])
    assert torch.equal(dual.cos_sin_cache[NATIVE:], yarn.cos_sin_cache)
    assert torch.equal(dual.axis_map, yarn.axis_map)

    # Growing the table (the server's rope reserve) extends the YaRN range at YaRN positions.
    needed = 5 * NATIVE + 7
    dual._ensure_cos_sin_cache_length(needed)
    yarn._ensure_cos_sin_cache_length(needed)
    assert dual.cos_sin_cache.shape[0] > NATIVE + needed
    assert torch.equal(dual.cos_sin_cache[:NATIVE], native.cos_sin_cache[:NATIVE])
    assert torch.equal(dual.cos_sin_cache[NATIVE:], yarn.cos_sin_cache)


@pytest.mark.parametrize(
    "rope_scaling, max_position",
    [
        (dict(MROPE, rope_type="yarn", factor=4.0, original_max_position_embeddings=4 * NATIVE), 4 * NATIVE),
        (dict(MROPE, rope_type="default"), 4 * NATIVE),
    ],
)
def test_only_an_extending_yarn_mrope_stacks(rope_scaling, max_position):
    """A YaRN rope that does not extend past its native window, or no YaRN, keeps one table."""
    assert not isinstance(_rope(rope_scaling, max_position, torch.float32), DualRangeMRotaryEmbedding)


def test_offset_moves_all_three_components_of_each_request():
    positions = torch.tensor([[0, 1, 0, 1, 2, 5], [0, 1, 3, 4, 5, 5], [0, 1, 2, 9, 9, 5]])
    before = positions.clone()
    moved = offset_mrope_positions(positions, [0, NATIVE, 0], [2, 3, 1])
    shift = torch.tensor([0, 0, NATIVE, NATIVE, NATIVE, 0])
    assert torch.equal(moved, before + shift)
    assert torch.equal(positions, before)  # a request's stored M-RoPE positions may be a view of this tensor
    assert torch.equal(offset_mrope_positions(positions, [NATIVE] * 3, None), before + NATIVE)
    with pytest.raises(RuntimeError):
        offset_mrope_positions(positions, [0, NATIVE], None)


@pytest.mark.parametrize(
    "mode, extend_lens, spec_info, tokens",
    [
        (ForwardMode.DECODE, None, None, [1, 1, 1]),
        (ForwardMode.EXTEND, [4, 1, 2], None, [4, 1, 2]),
        (ForwardMode.TARGET_VERIFY, None, object(), [3, 3, 3]),
    ],
)
def test_forward_batch_maps_tokens_to_their_request(mode, extend_lens, spec_info, tokens):
    offsets = [NATIVE, 0, NATIVE]
    total = sum(tokens)
    positions = torch.arange(total).unsqueeze(0).repeat(3, 1)
    forward_batch = SimpleNamespace(forward_mode=mode, spec_info=spec_info, mrope_positions=positions)
    batch = SimpleNamespace(
        reqs=[SimpleNamespace(rope_position_offset=o) for o in offsets], extend_lens=extend_lens
    )
    expected = positions + torch.repeat_interleave(torch.tensor(offsets), torch.tensor(tokens))
    assert torch.equal(_offset_rope_ranges(forward_batch, batch), expected)


@pytest.mark.parametrize(
    "prompt_len, requested, clamped, native, bound",
    [
        (NATIVE - 40, 40, 40, True, 40),  # the last position, NATIVE - 1, is still a native row
        (NATIVE - 40, 41, 41, False, 41),
        (NATIVE - UNBOUNDED_NATIVE_OUTPUT_ROOM, None, 10**6, True, UNBOUNDED_NATIVE_OUTPUT_ROOM),
        (NATIVE - UNBOUNDED_NATIVE_OUTPUT_ROOM + 1, None, 10**6, False, 10**6),
    ],
)
def test_admission_picks_native_only_when_the_request_fits(prompt_len, requested, clamped, native, bound):
    window = RopeWindow(native_positions=NATIVE)
    choice = window.choose(prompt_len=prompt_len, requested_max_new_tokens=requested, max_new_tokens=clamped)
    assert choice.position_offset == (0 if native else NATIVE)
    assert choice.max_new_tokens == bound
    if native:
        assert prompt_len + choice.max_new_tokens <= NATIVE


@pytest.mark.parametrize("client_key", (None, "tenant"))
def test_modes_never_share_cache_entries(client_key):
    """Native and YaRN KV differ for the same tokens: radix and storage keys must differ, and a YaRN request must keep
    the client's namespace (records stored before per-request rope were all YaRN)."""
    window = RopeWindow(native_positions=NATIVE)
    reqs = []
    for max_new in (8, NATIVE):
        req = SimpleNamespace(
            rid="r", origin_input_ids=[1] * 100, extra_key=client_key, cache_salt=None,
            sampling_params=SimpleNamespace(max_new_tokens=max_new, min_new_tokens=0),
        )
        window.assign(req, max_new)
        reqs.append(req)
    native, yarn = reqs
    assert (native.rope_position_offset, yarn.rope_position_offset) == (0, NATIVE)
    assert yarn.extra_key == client_key
    assert native.extra_key != yarn.extra_key
    assert storage_namespace_seed(native.extra_key, None) != storage_namespace_seed(yarn.extra_key, None)


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-q"]))
