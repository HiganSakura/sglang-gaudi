"""The padded-region fill must not reach Triton on HPU.

``sglang/kernels/ops/moe/fill_padded_rows.py`` is a Triton kernel.  Gaudi has no
Triton driver, so the EP/DP padded-row path (``--ep-size 8`` with
``--moe-a2a-backend none``) died on the first forward with
``RuntimeError: 0 active drivers ([])`` (``~/E43`` on ``gaudi-host``).  The
guard is ``_can_fuse_padded_region``, so that is what these cases pin: an
``"hpu"`` device must be refused so the callers fall back to their eager
boolean-mask path, and every other device must be unaffected.
"""

from __future__ import annotations

import unittest

import torch

from sglang.kernels.ops.moe.fill_padded_rows import _can_fuse_padded_region
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=1, stage="base-a", runner_config="cpu")


class _RowMajorView:
    """The three tensor attributes the predicate reads, and nothing else.

    ``torch.device("hpu")`` is constructible on a host with no Gaudi present,
    so the device branch is exercised without a device.
    """

    def __init__(self, device_type: str, dim: int = 2, stride_col: int = 1):
        self.device = torch.device(device_type)
        self._dim = dim
        self._stride_col = stride_col

    def dim(self) -> int:
        return self._dim

    def stride(self, index: int) -> int:
        return self._stride_col if index == 1 else 0


class TestPaddedRegionGuardOnHpu(unittest.TestCase):
    def test_hpu_device_is_refused(self):
        self.assertFalse(_can_fuse_padded_region(_RowMajorView("hpu")))

    def test_hpu_is_refused_for_a_contiguous_2d_tensor(self):
        # The shape checks pass here, so the device is the only reason to
        # refuse, and it must win.
        view = _RowMajorView("hpu")
        self.assertEqual(view.dim(), 2)
        self.assertEqual(view.stride(1), 1)
        self.assertFalse(_can_fuse_padded_region(view))

    def test_other_devices_keep_the_fused_path(self):
        for device_type in ("cpu", "cuda", "xpu"):
            with self.subTest(device_type=device_type):
                self.assertTrue(_can_fuse_padded_region(_RowMajorView(device_type)))

    def test_shape_checks_still_apply(self):
        self.assertFalse(_can_fuse_padded_region(_RowMajorView("cpu", dim=1)))
        self.assertFalse(_can_fuse_padded_region(_RowMajorView("cpu", stride_col=2)))
        self.assertTrue(_can_fuse_padded_region(torch.zeros(4, 8, dtype=torch.int32)))


if __name__ == "__main__":
    unittest.main()
