"""``Qwen4ExpPLELayer.decode_step`` (the tensor-only decode a Gaudi card compiles) against ``forward``.

``forward`` lays a decode batch out as padded rows of width one, scatters and gathers through the batch's token
layout and reads its state from the request pool; ``decode_step`` is its closed form for one real token a request.
The layer here is the real one around a stub n-gram embedding: three steps over two requests on slots that are
neither contiguous nor ordered, so a wrong window shift or slot shows in the second and third step.
"""

import unittest
from types import SimpleNamespace
from unittest import mock

import torch
from torch import nn

from sglang.srt.model_executor.forward_batch_info import ForwardMode
from sglang.srt.models import qwen4_exp
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=10, suite="base-a-test-cpu")

HIDDEN, STREAMS, EMBED, KERNEL, DILATION, SLOTS = 12, 4, 20, 4, 3, 7
CHANNELS = HIDDEN * STREAMS
STATE_LEN = (KERNEL - 1) * DILATION


class _Linear(nn.Linear):
    """The (output, bias) pair of the model's linear layers."""

    def forward(self, x):
        return super().forward(x), None


def _layer() -> qwen4_exp.Qwen4ExpPLELayer:
    layer = qwen4_exp.Qwen4ExpPLELayer.__new__(qwen4_exp.Qwen4ExpPLELayer)
    nn.Module.__init__(layer)
    layer.layer_id = 1
    layer.hidden_size, layer.hc_count, layer.conv_channels = HIDDEN, STREAMS, CHANNELS
    layer.short_conv_dilation, layer.short_conv_state_len = DILATION, STATE_LEN
    layer.key_proj = _Linear(EMBED, CHANNELS, bias=False)
    layer.value_proj = _Linear(EMBED, HIDDEN, bias=False)
    for name in ("norm_key", "norm_query", "norm_conv"):
        setattr(layer, name, qwen4_exp.Qwen4ExpPLEGroupedNorm(CHANNELS, group_size=HIDDEN))
    layer.conv1d = nn.Conv1d(CHANNELS, CHANNELS, KERNEL, groups=CHANNELS, dilation=DILATION, bias=False)
    layer._prefetch_state = None
    for parameter in layer.parameters():
        parameter.requires_grad_(False)
        parameter.copy_(torch.randn(parameter.shape) * 0.3)
    return layer


def _batch(state_indices: torch.Tensor) -> qwen4_exp._PLEBatch:
    count = state_indices.shape[0]
    return qwen4_exp._PLEBatch(
        mode=ForwardMode.DECODE,
        use_decode_fast_path=False,
        physical_tokens=count,
        processed_tokens=count,
        lengths=torch.ones(count, dtype=torch.long),
        row_width=1,
        req_indices=torch.arange(count),
        token_offsets=torch.zeros(count, dtype=torch.long),
        valid_tokens=torch.ones(count, dtype=torch.bool),
        state_indices=state_indices,
        ngram_context=None,
        ngram_req_indices=None,
        ngram_token_offsets=None,
        ngram_eos_token_id=None,
    )


class _Rows(nn.Module):
    """An n-gram embedding that returns the rows it was given."""

    enable_ple_fusion = False

    def __init__(self, rows: torch.Tensor):
        super().__init__()
        self.rows = rows

    def forward(self, batch, forward_batch):
        return self.rows


class TestPLEDecodeStep(unittest.TestCase):
    def test_matches_forward_over_consecutive_steps(self):
        torch.manual_seed(0)
        state_indices = torch.tensor([5, 2])
        batch = _batch(state_indices)
        forward_batch = SimpleNamespace(mamba_track_indices=None, mamba_track_mask=None)
        layer = _layer()
        initial = torch.randn(SLOTS, CHANNELS, STATE_LEN)
        reference_state, step_state = initial.clone(), initial.clone()
        pool = SimpleNamespace(short_conv_layer_cache=lambda layer_id: reference_state)
        for step in range(3):
            hidden = torch.randn(2, CHANNELS)
            rows = torch.randn(2, EMBED)
            layer.ple_embedding = _Rows(rows)
            with mock.patch.object(qwen4_exp, "get_req_to_token_pool", return_value=pool):
                expected = layer(hidden, forward_batch, batch)
            actual = layer.decode_step(hidden, rows, state_indices, step_state)
            with self.subTest(step=step):
                torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-6)
                torch.testing.assert_close(step_state, reference_state, rtol=0, atol=0)
        # The requests' slots moved; no other slot was touched.
        untouched = [slot for slot in range(SLOTS) if slot not in state_indices.tolist()]
        torch.testing.assert_close(step_state[untouched], initial[untouched], rtol=0, atol=0)
        self.assertFalse(torch.equal(step_state[5], initial[5]))


class TestDecodeNGramIdsOnHost(unittest.TestCase):
    """``_decode_ngram_ids_on_host`` (numpy, Gaudi's decode path) against ``Qwen4ExpNGramEmbedding._hash_contexts``
    (torch) on the checkpoint's multipliers and head vocabularies, with EOS at every history position."""

    EOS, NGRAM, HEADS = 248044, 3, 8

    def test_matches_torch_hash(self):
        multipliers = torch.tensor(
            qwen4_exp.ple_layer_multipliers(seed=1234, unigram_vocab_size=248320, ple_layer_index=0, size=self.NGRAM),
            dtype=torch.long,
        )
        sizes = qwen4_exp.ple_head_vocab_sizes(
            ngram_vocab_size_base=10_000_000, first_head=0, num_heads=(self.NGRAM - 1) * self.HEADS
        )
        sizes_t = torch.tensor(sizes, dtype=torch.long)
        offsets_t = torch.tensor([sum(sizes[:i]) for i in range(len(sizes))], dtype=torch.long)
        embedding = SimpleNamespace(
            ngram_size=self.NGRAM, heads_per_ngram=self.HEADS, eos_token_id=self.EOS, enable_ple_fusion=False,
            _hash_tables=lambda device: (multipliers, sizes_t, offsets_t),
        )
        embedding._shift_right_ignore_eos = lambda tensor, n: qwen4_exp.Qwen4ExpNGramEmbedding._shift_right_ignore_eos(
            embedding, tensor, n
        )
        generator = torch.Generator().manual_seed(0)
        contexts = torch.randint(0, 248320, (64, self.NGRAM), generator=generator)
        # Every EOS pattern over the three columns, and the largest token ids.
        for row in range(8):
            for column in range(self.NGRAM):
                if row >> column & 1:
                    contexts[row, column] = self.EOS
        contexts[8:12] = 248319
        pool = SimpleNamespace(ple_window_cache=None)
        with mock.patch.object(qwen4_exp, "get_req_to_token_pool", return_value=pool):
            expected = qwen4_exp.Qwen4ExpNGramEmbedding._hash_contexts(embedding, contexts)
        actual = qwen4_exp._decode_ngram_ids_on_host(
            contexts.numpy(), multipliers.numpy(), sizes_t.numpy(), offsets_t.numpy(),
            eos_token_id=self.EOS, heads_per_ngram=self.HEADS,
        )
        torch.testing.assert_close(torch.from_numpy(actual), expected, rtol=0, atol=0)


if __name__ == "__main__":
    unittest.main()
