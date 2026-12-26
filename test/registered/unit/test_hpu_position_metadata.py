"""CPU checks for HPU prefill position construction from scheduler mirrors."""

from __future__ import annotations

import unittest
from unittest import mock

import torch

from sglang.srt.model_executor import forward_batch_info


class TestHpuPositionMetadata(unittest.TestCase):
    def test_hpu_positions_reuse_cpu_mirrors_without_tensor_to_cpu(self):
        prefix_lens = torch.tensor([2, 5], dtype=torch.int32)
        seq_lens = torch.tensor([3, 2], dtype=torch.int32)
        original_to = torch.Tensor.to

        def reject_host_copy(tensor, *args, **kwargs):
            if args and args[0] == "cpu":
                raise AssertionError("position path must not copy HPU lengths to CPU")
            if "device" in kwargs and kwargs["device"] == "cpu":
                raise AssertionError("position path must not copy HPU lengths to CPU")
            return original_to(tensor, *args, **kwargs)

        with mock.patch.object(forward_batch_info, "is_hpu", return_value=True):
            with mock.patch.object(torch.Tensor, "to", new=reject_host_copy):
                positions, extend_start_loc = forward_batch_info.compute_position_torch(
                    prefix_lens,
                    seq_lens,
                    [2, 5],
                    [3, 2],
                )
        self.assertEqual(positions.tolist(), [2, 3, 4, 5, 6])
        self.assertEqual(extend_start_loc.tolist(), [0, 3])

    def test_hpu_positions_require_cpu_mirrors(self):
        with mock.patch.object(forward_batch_info, "is_hpu", return_value=True):
            with self.assertRaisesRegex(RuntimeError, "requires the scheduler's CPU length mirrors"):
                forward_batch_info.compute_position_torch(
                    torch.tensor([2], dtype=torch.int32),
                    torch.tensor([3], dtype=torch.int32),
                )

    def test_hpu_positions_reject_mismatched_cpu_mirrors(self):
        with mock.patch.object(forward_batch_info, "is_hpu", return_value=True):
            with self.assertRaisesRegex(ValueError, "CPU mirrors must match"):
                forward_batch_info.compute_position_torch(
                    torch.tensor([2, 4], dtype=torch.int32),
                    torch.tensor([3, 1], dtype=torch.int32),
                    [2],
                    [3, 1],
                )


if __name__ == "__main__":
    unittest.main()


class TestEngramHoist(unittest.TestCase):
    """The decode engram gather runs outside the captured step.

    The gather is host-bound on Gaudi (fp8/e8m0 table in host memory), and its
    device-to-host leg drains the pipeline: the census put it at 14.2 s of a
    15.3 s decode step. So the model gathers up front and the captured body
    consumes the result.
    """

    def test_engram_forward_takes_a_precomputed_embedding(self):
        import inspect

        from sglang.srt.layers import engram as engram_module

        source = inspect.getsource(engram_module.Engram.forward)
        self.assertIn("emb: Optional[torch.Tensor] = None", source)
        self.assertIn("if emb is None:", source)

    def test_the_capture_body_accepts_precomputed_embeddings(self):
        import inspect

        from sglang.srt.models import deepseek_v4

        source = inspect.getsource(
            deepseek_v4.DeepseekV4Model._forward_layers_hc_pre_from_prev
        )
        self.assertIn("engram_embs", inspect.signature(
            deepseek_v4.DeepseekV4Model._forward_layers_hc_pre_from_prev
        ).parameters)

    def test_the_precompute_runs_per_layer_slot(self):
        import inspect

        from sglang.srt.models import deepseek_v4

        source = inspect.getsource(
            deepseek_v4.DeepseekV4Model._precompute_engram_embeddings
        )
        # One slot per layer in the loop's range, so the body indexes it with
        # the same offset the gather used.
        self.assertIn("for i in range(self.start_layer, self.end_layer):", source)
        self.assertIn("slots.append(None)", source)
        self.assertIn("engram.embed(", source)

    def test_decode_passes_the_embeddings_into_the_capture(self):
        import inspect

        from sglang.srt.models import deepseek_v4

        source = inspect.getsource(deepseek_v4.DeepseekV4Model.forward)
        self.assertIn("engram_embs = self._precompute_engram_embeddings(", source)
        self.assertIn("engram_embs,", source)
