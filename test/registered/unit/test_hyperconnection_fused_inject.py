"""``GatedResidual.fuse_inject_into_down``: the mix's down projection and the combine's inject gate as one GEMM gives
the unfused mix and combine (to BF16 rounding of a 260- against a 256-row GEMM), with the weights as views of one
tensor and nothing else changed."""

import unittest
from unittest import mock

import torch

from sglang.srt.layers import hyperconnection
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


def _module() -> hyperconnection.GatedResidual:
    config = hyperconnection.HyperConnectionConfig(
        hc_count=4, hidden_size=64, params_dtype=torch.bfloat16, hc_lowrank=16, hc_per_branch_norm=True
    )
    # The tensor-op form (Gaudi's): no torch.compile of the mix and combine.
    with mock.patch.object(hyperconnection, "_is_hpu", True):
        module = hyperconnection.GatedResidual(config, use_mix=True, use_combine=True)
    with torch.no_grad():
        for parameter in module.parameters():
            parameter.copy_(torch.randn(parameter.shape) * 0.1)
    return module


class TestFusedInject(unittest.TestCase):
    def test_matches_unfused(self):
        torch.manual_seed(0)
        module = _module()
        hyper_input = torch.randn(3, 256).to(torch.bfloat16)
        block_output = torch.randn(3, 64).to(torch.bfloat16)
        with torch.no_grad():
            mixed, residual = module.mix(hyper_input)
            combined = module.combine(block_output, residual)
            down = module.input_mix_weight_down.weight.detach().clone()
            inject = module.block_inject_weight.weight.detach().clone()
            module.fuse_inject_into_down()
            fused_mixed, fused_residual = module.mix(hyper_input)
            fused_combined = module.combine(block_output, fused_residual)
        self.assertEqual(len(fused_residual), 3)
        torch.testing.assert_close(fused_mixed, mixed, rtol=2e-2, atol=2e-2)
        torch.testing.assert_close(fused_combined, combined, rtol=2e-2, atol=2e-2)
        # The weights are unchanged and are views of the fused tensor.
        torch.testing.assert_close(module.input_mix_weight_down.weight, down, rtol=0, atol=0)
        torch.testing.assert_close(module.block_inject_weight.weight, inject, rtol=0, atol=0)
        storage = module._down_inject_weight.untyped_storage().data_ptr()
        self.assertEqual(module.input_mix_weight_down.weight.untyped_storage().data_ptr(), storage)
        self.assertEqual(module.block_inject_weight.weight.untyped_storage().data_ptr(), storage)
        self.assertNotIn("_down_inject_weight", module.state_dict())


if __name__ == "__main__":
    unittest.main()
