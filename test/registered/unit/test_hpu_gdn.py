"""The Gaudi GDN ops (``hardware_backend.hpu.gdn``) against token-by-token references.

The chunked prefill is a reformulation (WY form, matmul-only inverse, sequences padded into ``[B, chunks, C]``); these
cases pin it to the plain recurrence across chunk boundaries, ragged lengths, short sequences and carried-in state.
Set ``SGLANG_TEST_DEVICE=hpu`` to run on a Gaudi card.
"""

from __future__ import annotations

import os
import unittest

import torch
import torch.nn.functional as F

from sglang.srt.hardware_backend.hpu import gdn
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=10, stage="base-a", runner_config="cpu")

DEVICE = os.environ.get("SGLANG_TEST_DEVICE", "cpu")
if DEVICE == "hpu":
    import habana_frameworks.torch  # noqa: F401
else:
    # On a Gaudi host the module compiles its cores with hpu_backend; the CPU cases check the eager functions.
    gdn._chunk_core = gdn._chunk_core_eager
    gdn._conv_core = gdn._conv_core_eager


def _recurrence(q, k, v, g, beta, state, scale):
    """Per-token gated delta rule on one sequence: q/k [T, HV, K], v [T, HV, V], state [HV, V, K] (VK)."""
    q = q * torch.rsqrt((q * q).sum(-1, keepdim=True) + 1e-6) * scale
    k = k * torch.rsqrt((k * k).sum(-1, keepdim=True) + 1e-6)
    out = []
    for t in range(q.shape[0]):
        state = state * torch.exp(g[t])[:, None, None]
        delta = (v[t] - torch.einsum("hvk,hk->hv", state, k[t])) * beta[t][:, None]
        state = state + delta[:, :, None] * k[t][:, None, :]
        out.append(torch.einsum("hvk,hk->hv", state, q[t]))
    return torch.stack(out), state


class TestChunkGatedDeltaRule(unittest.TestCase):
    def test_matches_recurrence_across_ragged_sequences(self):
        """Lengths straddle the 64-token chunk (1, 63, 64, 130) and every sequence starts from a nonzero slot state."""
        torch.manual_seed(0)
        heads, value_heads, dim = 2, 6, 32
        lengths = [130, 1, 64, 63]
        total = sum(lengths)
        q = torch.randn(1, total, heads, dim)
        k = torch.randn(1, total, heads, dim)
        v = torch.randn(1, total, value_heads, dim)
        g = -torch.rand(1, total, value_heads) * 0.5
        beta = torch.rand(1, total, value_heads)
        pool = torch.randn(9, value_heads, dim, dim) * 0.1
        slots = torch.tensor([7, 2, 5, 3], dtype=torch.int32)
        # A new request (no initial state) starts from zero whatever its slot holds: HPU does not clear slots.
        has_initial = torch.tensor([True, False, True, False])
        expected_pool = pool.clone()

        dev = torch.device(DEVICE)
        pool_dev = pool.to(dev, copy=True)
        # The prefix cache's snapshot: the state at the start of a chunk (after 128 tokens of the first sequence, all
        # 64 of the third, none of the fourth); -1 takes none.
        track = torch.tensor([2, -1, 1, 0])
        out, _, snapshot = gdn.chunk_gated_delta_rule(
            q.to(dev), k.to(dev), v.to(dev), g.to(dev), beta.to(dev),
            ssm_states=pool_dev, cache_indices=slots.to(dev), seq_lens_cpu=lengths, has_initial_state=has_initial.to(dev),
            track_chunks=track.to(dev),
        )
        out, snapshot = out.cpu(), snapshot.cpu()

        repeat = value_heads // heads
        start = 0
        snapshots_expected = []
        for length, slot, initial in zip(lengths, slots.tolist(), has_initial.tolist()):
            span = slice(start, start + length)
            ref_out, ref_state = _recurrence(
                q[0, span].repeat_interleave(repeat, 1), k[0, span].repeat_interleave(repeat, 1), v[0, span],
                g[0, span], beta[0, span], pool[slot] if initial else torch.zeros_like(pool[slot]), dim**-0.5,
            )
            expected_pool[slot] = ref_state
            torch.testing.assert_close(out[0, span], ref_out, atol=2e-4, rtol=2e-4)
            row = len(snapshots_expected)
            if track[row] < 0:
                snapshots_expected.append(torch.zeros_like(ref_state))
            else:
                tracked = slice(start, start + int(track[row]) * gdn.CHUNK)
                snapshots_expected.append(
                    _recurrence(
                        q[0, tracked].repeat_interleave(repeat, 1), k[0, tracked].repeat_interleave(repeat, 1),
                        v[0, tracked], g[0, tracked], beta[0, tracked],
                        pool[slot] if initial else torch.zeros_like(pool[slot]), dim**-0.5,
                    )[1]
                    if int(track[row]) > 0
                    else (pool[slot] if initial else torch.zeros_like(pool[slot]))
                )
            start += length
        torch.testing.assert_close(pool_dev.cpu(), expected_pool, atol=2e-4, rtol=2e-4)
        torch.testing.assert_close(snapshot, torch.stack(snapshots_expected), atol=2e-4, rtol=2e-4)

    def test_no_snapshot_without_track_chunks(self):
        dev = torch.device(DEVICE)
        x = torch.randn(1, 5, 1, 8, device=dev)
        _, _, snapshot = gdn.chunk_gated_delta_rule(
            x, x, x, -torch.rand(1, 5, 1, device=dev), torch.rand(1, 5, 1, device=dev),
            ssm_states=torch.zeros(2, 1, 8, 8, device=dev), cache_indices=torch.tensor([1], device=dev),
            seq_lens_cpu=[5], has_initial_state=torch.zeros(1, dtype=torch.bool, device=dev),
        )
        self.assertIsNone(snapshot)

    def test_decode_step_continues_prefill_state(self):
        """A prefill of T tokens then one decode step equals the recurrence over T + 1 tokens."""
        torch.manual_seed(1)
        heads, value_heads, dim, length = 1, 3, 16, 70
        q = torch.randn(1, length + 1, heads, dim)
        k = torch.randn(1, length + 1, heads, dim)
        v = torch.randn(1, length + 1, value_heads, dim)
        g = -torch.rand(1, length + 1, value_heads)
        beta = torch.rand(1, length + 1, value_heads)
        dev = torch.device(DEVICE)
        pool = torch.zeros(2, value_heads, dim, dim, device=dev)
        slot = torch.tensor([1], dtype=torch.int32, device=dev)
        gdn.chunk_gated_delta_rule(
            q[:, :length].to(dev), k[:, :length].to(dev), v[:, :length].to(dev), g[:, :length].to(dev),
            beta[:, :length].to(dev), ssm_states=pool, cache_indices=slot, seq_lens_cpu=[length],
            has_initial_state=torch.zeros(1, dtype=torch.bool, device=dev),
        )
        step = gdn.recurrent_step(
            q[0, length:].to(dev), k[0, length:].to(dev), v[0, length:].to(dev), g[0, length:].to(dev),
            beta[0, length:].to(dev), ssm_states=pool, cache_indices=slot, scale=dim**-0.5,
        ).cpu()
        ref_out, ref_state = _recurrence(
            q[0].repeat_interleave(value_heads, 1), k[0].repeat_interleave(value_heads, 1), v[0], g[0], beta[0],
            torch.zeros(value_heads, dim, dim), dim**-0.5,
        )
        torch.testing.assert_close(step, ref_out[-1:], atol=2e-4, rtol=2e-4)
        torch.testing.assert_close(pool[1].cpu(), ref_state, atol=2e-4, rtol=2e-4)


class TestCausalConv1d(unittest.TestCase):
    def test_prefill_then_update_matches_full_convolution(self):
        """Ragged prefill (lengths 1, 2, 9 against a 3-column history), with and without carried state, then one update."""
        torch.manual_seed(2)
        dim, width = 8, 4
        lengths = [9, 1, 2]
        has_initial = torch.tensor([True, False, True])
        weight = torch.randn(dim, width)
        bias = torch.randn(dim)
        x = torch.randn(sum(lengths), dim)
        states = torch.randn(5, width - 1, dim)  # taps-major, as the HPU pool allocates it
        slots = torch.tensor([4, 1, 2], dtype=torch.int32)
        dev = torch.device(DEVICE)
        states_dev = states.to(dev, copy=True)
        out = gdn.causal_conv1d_fn(
            x.t().to(dev), weight.to(dev), bias.to(dev), conv_states=states_dev,
            query_start_loc=None, seq_lens_cpu=lengths, cache_indices=slots.to(dev),
            has_initial_state=has_initial.to(dev), activation="silu",
        ).t().cpu()
        nxt = torch.randn(3, dim)
        step = gdn.causal_conv1d_update(
            nxt.to(dev), states_dev, weight.to(dev), bias.to(dev), "silu", conv_state_indices=slots.to(dev)
        ).cpu()

        start = 0
        for i, (length, slot) in enumerate(zip(lengths, slots.tolist())):
            history = states[slot].t() if has_initial[i] else torch.zeros(dim, width - 1)
            seq = torch.cat([history, x[start : start + length].t(), nxt[i : i + 1].t()], dim=1)
            full = F.silu(F.conv1d(seq[None], weight[:, None], bias, groups=dim))[0].t()
            torch.testing.assert_close(out[start : start + length], full[:length], atol=1e-5, rtol=1e-5)
            torch.testing.assert_close(step[i], full[length], atol=1e-5, rtol=1e-5)
            torch.testing.assert_close(states_dev[slot].cpu(), seq[:, -(width - 1) :].t(), atol=0, rtol=0)
            start += length



@unittest.skipUnless(DEVICE == "hpu", "the BF16-state step's update is a native Gaudi kernel")
class TestDecodeStepBf16State(unittest.TestCase):
    """The MME decode step on a BF16 stacked pool against the PyTorch step on an FP32 copy of it."""

    def test_matches_fp32_step(self):
        from sglang.srt.hardware_backend.hpu import gdn_native
        from sglang.srt.layers.attention.linear.kernels import gdn_hpu

        gdn_native.load()

        torch.manual_seed(0)
        heads, value_heads, batch, slots, layers, taps = 2, 6, 5, 9, 3, 4
        width = (2 * heads + value_heads) * 128
        dev = torch.device(DEVICE)
        mixed = torch.randn(batch, width, dtype=torch.bfloat16)
        a, b = torch.randn(batch, value_heads), torch.randn(batch, value_heads)
        conv = torch.randn(slots, taps - 1, width, dtype=torch.bfloat16)
        weights = torch.randn(width, taps) * 0.3
        A_log, dt_bias = torch.randn(value_heads) * 0.5, torch.randn(value_heads) * 0.5
        pool = (torch.randn(layers, slots, value_heads, 128, 128) * 0.05).to(torch.bfloat16)
        index = torch.tensor([4, 1, 7, 2, 8], dtype=torch.int32)
        args = [t.to(dev) for t in (mixed, a, b)]

        ref_pool, ref_conv = pool.float().to(dev), conv.clone().to(dev)
        ref = gdn_hpu._decode_step_torch(
            *args, conv_states=ref_conv, conv_weights=weights.to(dev), conv_bias=None, activation="silu",
            A_log=A_log.to(dev), dt_bias=dt_bias.to(dev), ssm_pool=ref_pool, pool_layer=1, cache_indices=index.to(dev),
        )
        step = torch.compile(gdn_hpu._decode_step_graph_mme, backend="hpu_backend", dynamic=False)
        mme_pool, mme_conv = pool.clone().to(dev), conv.clone().to(dev)
        out = step(*args, mme_conv, weights.to(dev), None, A_log.to(dev), dt_bias.to(dev), mme_pool, index.to(dev), 1)

        torch.testing.assert_close(out.float().cpu(), ref.float().cpu(), atol=3e-2, rtol=3e-2)
        torch.testing.assert_close(mme_pool.float().cpu(), ref_pool.cpu(), atol=2e-3, rtol=2e-2)
        torch.testing.assert_close(mme_conv.cpu(), ref_conv.cpu())
        torch.testing.assert_close(mme_pool[0].cpu(), pool[0])

if __name__ == "__main__":
    unittest.main()
