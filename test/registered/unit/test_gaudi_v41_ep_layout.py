"""The V4.1 Gaudi port refuses an expert layout it has not qualified.

The served contract splits the 384 routed experts EP8 across the eight Gaudi2
cards and runs them with ``--moe-a2a-backend none``.  Only that layout is
verified on silicon (``dsv4/EP_LAYOUT_PLAN.md``, "Verified on silicon"); the
neighbouring pad-free ``--ep-size 4`` is untested (explicit-unknowns 6),
``--ep-size 2`` still pads the experts, and the all-to-all backends have no
Gaudi dispatcher.  Nothing in the model checks ``ep_size``, so a wrong layout is
served rather than refused (``dsv4/BATCHED_SERVING_INVENTORY.md`` day-1 M1
records the gap), and the dangerous value is the *default*: an unset
``--ep-size`` resolves to 1.

These tests pin the predicate and the wiring; the deployment-level check is
that the served command carries ``--ep-size 8 --moe-a2a-backend none``.
"""

from __future__ import annotations

import inspect
import unittest
from types import SimpleNamespace

from sglang.srt.arg_groups import deepseek_v4_hook
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=1, stage="base-a", runner_config="cpu")


def _cfg(ep_size, moe_a2a_backend="none"):
    return SimpleNamespace(ep_size=ep_size, moe_a2a_backend=moe_a2a_backend)


class TestRequireSupportedExpertParallel(unittest.TestCase):
    def test_ep8_with_no_a2a_is_accepted(self):
        self.assertIsNone(deepseek_v4_hook.require_supported_expert_parallel(_cfg(8)))

    def test_a_smaller_ep_is_refused(self):
        for ep_size in (1, 2, 4):
            with self.subTest(ep_size=ep_size):
                with self.assertRaises(ValueError) as raised:
                    deepseek_v4_hook.require_supported_expert_parallel(_cfg(ep_size))
                message = str(raised.exception)
                self.assertIn("--ep-size 8", message)
                self.assertIn("split EP8", message)

    def test_a_larger_ep_is_refused(self):
        with self.assertRaises(ValueError):
            deepseek_v4_hook.require_supported_expert_parallel(_cfg(16))

    def test_an_all_to_all_backend_is_refused(self):
        for backend in ("deepep", "megamoe", "mori"):
            with self.subTest(moe_a2a_backend=backend):
                with self.assertRaises(ValueError) as raised:
                    deepseek_v4_hook.require_supported_expert_parallel(_cfg(8, backend))
                self.assertIn("--moe-a2a-backend none", str(raised.exception))

    def test_the_hpu_branch_calls_it(self):
        """The predicate is worthless unwired; pin the call inside the gate.

        The HPU block is the branch a Gaudi serve takes, so the call has to sit
        there rather than after the CUDA and NPU paths.  Off the HPU branch (and
        off the ``deepseek_v41`` model, which returns before the block) the
        check is never reached, which is where the no-op belongs.
        """
        source = inspect.getsource(deepseek_v4_hook.validate_deepseek_v41_features)
        hpu_block = source.split("if get_platform().is_hpu:", 1)[1]
        # The expected shard count is the TP size, not the contract's 8: TP4 is
        # supported and must be checked against four shards, not eight.
        self.assertIn(
            "require_supported_expert_parallel(cfg, cfg.tp_size)",
            hpu_block.split("if cfg.enable_encoder", 1)[0],
        )


if __name__ == "__main__":
    unittest.main()
