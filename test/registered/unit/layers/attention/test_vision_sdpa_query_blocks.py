"""Bug regression: a large image's whole [heads, s, s] score matrix was allocated in one call and ran the
card out of memory; it must be scored one query block at a time, with the same output as one call."""

import pytest
import torch
import torch.nn.functional as F

from sglang.srt.layers.attention import vision
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=6, suite="base-a-test-cpu")

HEADS = 4
HEAD_DIM = 16


def _attention(softmax_in_single_precision: bool) -> vision.VisionSdpaAttention:
    return vision.VisionSdpaAttention(
        head_dim=HEAD_DIM,
        num_heads=HEADS,
        num_kv_heads=HEADS,
        flatten_batch=True,
        softmax_in_single_precision=softmax_in_single_precision,
    )


def _reference(q, k, v, cu_seqlens, scale):
    """One unblocked call per image, as before the blocks."""
    bounds = cu_seqlens.tolist()
    out = [
        F.scaled_dot_product_attention(
            q[:, :, s:e].float(), k[:, :, s:e].float(), v[:, :, s:e].float(), scale=scale
        )
        for s, e in zip(bounds[:-1], bounds[1:])
    ]
    return torch.cat(out, dim=2)


@pytest.mark.parametrize("single_precision", [False, True])
@pytest.mark.parametrize(
    "lengths",
    [
        [vision.VISION_QUERY_BLOCK * 3 + 17],  # one image over several blocks, ragged last block
        [100, vision.VISION_QUERY_BLOCK + 1, vision.VISION_QUERY_BLOCK],  # small, just over, exact
    ],
)
def test_query_blocks_match_one_call(monkeypatch, single_precision, lengths):
    torch.manual_seed(0)
    total = sum(lengths)
    cu_seqlens = torch.tensor([0] + list(torch.tensor(lengths).cumsum(0)), dtype=torch.int32)
    q, k, v = (torch.randn(total, HEADS, HEAD_DIM, dtype=torch.float32) for _ in range(3))
    attention = _attention(single_precision)

    widest = []
    attend = attention._attend

    def recording_attend(*, q, k, v, attention_mask):
        widest.append(q.shape[2])
        return attend(q=q, k=k, v=v, attention_mask=attention_mask)

    monkeypatch.setattr(attention, "_attend", recording_attend)
    out = attention.forward(q, k, v, bsz=1, cu_seqlens=cu_seqlens)

    expected = _reference(
        q.reshape(1, total, HEADS, HEAD_DIM).transpose(1, 2),
        k.reshape(1, total, HEADS, HEAD_DIM).transpose(1, 2),
        v.reshape(1, total, HEADS, HEAD_DIM).transpose(1, 2),
        cu_seqlens,
        attention.scale,
    )
    out = out.reshape(1, total, HEADS, HEAD_DIM).transpose(1, 2)
    torch.testing.assert_close(out, expected, rtol=1e-5, atol=1e-5)
    # No call scores more than one block of queries against an image.
    assert max(widest) <= vision.VISION_QUERY_BLOCK


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
