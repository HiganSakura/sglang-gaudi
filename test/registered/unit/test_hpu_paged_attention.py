"""The Gaudi paged GQA backend (``hardware_backend.hpu.attention.paged_backend``) against per-request causal attention.

The backend pads requests into one batch, reads keys in blocks folded by an online softmax and masks by absolute
position; these cases pin that to plain softmax attention over each request's own rows. The key block is shrunk to 64
so the fold spans several blocks. Set ``SGLANG_TEST_DEVICE=hpu`` to run on a Gaudi card.
"""

from __future__ import annotations

import os
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from sglang.srt.hardware_backend.hpu.attention import paged_backend
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=5, stage="base-a", runner_config="cpu")

DEVICE = os.environ.get("SGLANG_TEST_DEVICE", "cpu")
if DEVICE == "hpu":
    import habana_frameworks.torch  # noqa: F401

HEADS, KV_HEADS, DIM, ROWS, WIDTH = 6, 2, 32, 2048, 400


class _Pool:
    def __init__(self, device, dtype=torch.float32):
        self.k = torch.zeros(ROWS, KV_HEADS, DIM, device=device, dtype=dtype)
        self.v = torch.zeros(ROWS, KV_HEADS, DIM, device=device, dtype=dtype)

    def get_key_buffer(self, layer_id):
        return self.k

    def get_value_buffer(self, layer_id):
        return self.v

    def set_kv_buffer(self, layer, loc, k, v):
        self.k[loc.loc.long()] = k.view(-1, KV_HEADS, DIM)
        self.v[loc.loc.long()] = v.view(-1, KV_HEADS, DIM)


def _setup(kv_lens, device, *, cache_dtype=torch.float32, k_scale=None, v_scale=None):
    """A backend over a pool where request i (pool index i + 1) owns WIDTH distinct, shuffled rows."""
    torch.manual_seed(0)
    pool = _Pool(device, cache_dtype)
    req_to_token = torch.zeros(len(kv_lens) + 1, WIDTH, dtype=torch.int32)
    perm = torch.randperm(ROWS - 1) + 1
    for i in range(len(kv_lens)):
        req_to_token[i + 1] = perm[i * WIDTH : (i + 1) * WIDTH].int()
    runner = SimpleNamespace(
        device=torch.device(device),
        req_to_token_pool=SimpleNamespace(req_to_token=req_to_token.to(device)),
        token_to_kv_pool=pool,
    )
    layer = SimpleNamespace(
        layer_id=0, tp_q_head_num=HEADS, tp_k_head_num=KV_HEADS, qk_head_dim=DIM, v_head_dim=DIM,
        scaling=DIM**-0.5, is_cross_attention=False, k_scale_float=k_scale, v_scale_float=v_scale,
    )
    return paged_backend.HPUPagedAttnBackend(runner), pool, req_to_token, layer


def _reference(q, keys, values, first_pos):
    """q [Lq, H, D] at positions first_pos.., keys/values [L, KVH, D]."""
    group = HEADS // KV_HEADS
    k = keys.repeat_interleave(group, 1)
    v = values.repeat_interleave(group, 1)
    scores = torch.einsum("qhd,khd->hqk", q, k) * DIM**-0.5
    q_pos = torch.arange(first_pos, first_pos + q.shape[0])[:, None]
    scores = scores.masked_fill(torch.arange(k.shape[0])[None, :] > q_pos, float("-inf"))
    return torch.einsum("hqk,khd->qhd", scores.softmax(-1), v).reshape(q.shape[0], -1)


def _sdpa_stats_reference(q, k, v, mask, scale):
    """The fused-attention contract on CPU: output, row max and inverse row sum, where ``mask`` is True."""
    scores = (q.float() @ k.float().transpose(-1, -2)) * scale
    scores = scores.masked_fill(~mask, float("-inf"))
    row_max = scores.amax(-1, keepdim=True)
    weights = torch.exp(scores - row_max)
    total = weights.sum(-1, keepdim=True)
    return (weights @ v.float() / total).to(q.dtype), row_max, 1.0 / total


class TestHPUPagedAttention(unittest.TestCase):
    def setUp(self):
        if DEVICE == "cpu":
            # On a Gaudi host the module compiles with hpu_backend; the CPU case checks the eager functions.
            for name, eager in (
                ("_decode_attend", paged_backend._decode_attend_eager),
                ("_extend_attend", paged_backend._extend_attend_eager),
                ("_sdpa_stats", _sdpa_stats_reference),
            ):
                patcher = patch.object(paged_backend, name, eager)
                patcher.start()
                self.addCleanup(patcher.stop)

    @patch.object(paged_backend, "_KV_BLOCK", 64)
    def test_extend_with_prefixes_then_decode(self):
        dev = torch.device(DEVICE)
        prefix, extend = [0, 150, 37], [70, 3, 200]
        kv_lens = [p + e for p, e in zip(prefix, extend)]
        backend, pool, req_to_token, layer = _setup(kv_lens, DEVICE)
        for i, p in enumerate(prefix):  # the prefix rows already hold KV
            rows = req_to_token[i + 1, :p].long()
            pool.k[rows.to(dev)] = torch.randn(p, KV_HEADS, DIM).to(dev)
            pool.v[rows.to(dev)] = torch.randn(p, KV_HEADS, DIM).to(dev)

        total = sum(extend)
        q = torch.randn(total, HEADS * DIM)
        k = torch.randn(total, KV_HEADS * DIM)
        v = torch.randn(total, KV_HEADS * DIM)
        out_loc = torch.cat([req_to_token[i + 1, p : p + e] for i, (p, e) in enumerate(zip(prefix, extend))])
        batch = SimpleNamespace(
            batch_size=3, seq_lens_cpu=torch.tensor(kv_lens), extend_seq_lens_cpu=extend, extend_prefix_lens_cpu=prefix,
            req_pool_indices=torch.tensor([1, 2, 3], device=dev), out_cache_loc=out_loc.to(dev),
            forward_mode=SimpleNamespace(is_decode_or_idle=lambda: False),
        )
        backend.init_forward_metadata(batch)
        out = backend.forward_extend(q.to(dev), k.to(dev), v.to(dev), layer, batch).cpu()

        keys_all, values_all = pool.k.cpu(), pool.v.cpu()
        start = 0
        for i, (p, e) in enumerate(zip(prefix, extend)):
            rows = req_to_token[i + 1, : p + e].long()
            expected = _reference(q[start : start + e].view(e, HEADS, DIM), keys_all[rows], values_all[rows], p)
            torch.testing.assert_close(out[start : start + e], expected, atol=2e-5, rtol=2e-5)
            start += e

        # One decode token a request at position kv_len, written to the row after its last.
        dq = torch.randn(3, HEADS * DIM)
        dk = torch.randn(3, KV_HEADS * DIM)
        dv = torch.randn(3, KV_HEADS * DIM)
        loc = torch.stack([req_to_token[i + 1, n] for i, n in enumerate(kv_lens)])
        decode = SimpleNamespace(
            batch_size=3, seq_lens_cpu=torch.tensor(kv_lens) + 1, req_pool_indices=batch.req_pool_indices,
            out_cache_loc=loc.to(dev), forward_mode=SimpleNamespace(is_decode_or_idle=lambda: True),
        )
        backend.init_forward_metadata(decode)
        step = backend.forward_decode(dq.to(dev), dk.to(dev), dv.to(dev), layer, decode).cpu()
        keys_all, values_all = pool.k.cpu(), pool.v.cpu()
        for i, n in enumerate(kv_lens):
            rows = req_to_token[i + 1, : n + 1].long()
            expected = _reference(dq[i : i + 1].view(1, HEADS, DIM), keys_all[rows], values_all[rows], n)
            torch.testing.assert_close(step[i : i + 1], expected, atol=2e-5, rtol=2e-5)

    @unittest.skipUnless(DEVICE == "hpu", "PyTorch's CPU index_copy_ has no FP8 kernel")
    def test_fp8_cache_decode_applies_scales(self):
        """An FP8 cache holds K / k_scale and V / v_scale; decode must undo both and match attention on the
        dequantized rows."""
        dev = torch.device(DEVICE)
        kv_lens = [90, 5]
        k_scale, v_scale = 2.0, 0.5
        backend, pool, req_to_token, layer = _setup(
            kv_lens, DEVICE, cache_dtype=torch.float8_e4m3fn, k_scale=k_scale, v_scale=v_scale
        )
        for i, n in enumerate(kv_lens):
            rows = req_to_token[i + 1, :n].long().to(dev)
            pool.k[rows] = (torch.randn(n, KV_HEADS, DIM) / k_scale).to(torch.float8_e4m3fn).to(dev)
            pool.v[rows] = (torch.randn(n, KV_HEADS, DIM) / v_scale).to(torch.float8_e4m3fn).to(dev)
        dq = torch.randn(2, HEADS * DIM)
        dk = torch.randn(2, KV_HEADS * DIM)
        dv = torch.randn(2, KV_HEADS * DIM)
        loc = torch.stack([req_to_token[i + 1, n] for i, n in enumerate(kv_lens)])
        decode = SimpleNamespace(
            batch_size=2, seq_lens_cpu=torch.tensor(kv_lens) + 1, req_pool_indices=torch.tensor([1, 2], device=dev),
            out_cache_loc=loc.to(dev), forward_mode=SimpleNamespace(is_decode_or_idle=lambda: True),
        )
        backend.init_forward_metadata(decode)
        step = backend.forward_decode(dq.to(dev), dk.to(dev), dv.to(dev), layer, decode).float().cpu()
        keys_all = pool.k.cpu().float() * k_scale
        values_all = pool.v.cpu().float() * v_scale
        for i, n in enumerate(kv_lens):
            rows = req_to_token[i + 1, : n + 1].long()
            expected = _reference(dq[i : i + 1].view(1, HEADS, DIM), keys_all[rows], values_all[rows], n)
            torch.testing.assert_close(step[i : i + 1], expected, atol=1e-4, rtol=1e-4)


if __name__ == "__main__":
    unittest.main()
