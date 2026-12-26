"""The V4.1 Gaudi port refuses a request cap it would answer wrongly.

The C1 port carries one request at a time.  Nothing in the attention
orchestrator checks that, so a scheduler step holding two requests is not
rejected, it is answered wrong (``dsv4/BATCHED_SERVING_INVENTORY.md`` section
2 records the read; the reason it is silent is that the CSA2 state is a single
ring keyed by absolute position).  The dangerous value is the *default*: an
unset ``--max-running-requests`` is resolved to 256 before the model hook sees
it, so "the operator did not ask for batching" and "the operator asked for 8
requests" have to be refused the same way.

These tests pin the predicate and the wiring; the deployment-level check is
that the served command carries ``--max-running-requests 1``.
"""

from __future__ import annotations

import inspect
import unittest
from types import SimpleNamespace

from sglang.srt.arg_groups import deepseek_v4_hook
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=1, stage="base-a", runner_config="cpu")


def _cfg(max_running_requests):
    return SimpleNamespace(max_running_requests=max_running_requests)


class TestRequireSingleRequestCap(unittest.TestCase):
    def test_one_request_is_accepted(self):
        self.assertIsNone(deepseek_v4_hook.require_single_request_cap(_cfg(1)))

    def test_a_larger_cap_is_refused(self):
        with self.assertRaises(ValueError) as raised:
            deepseek_v4_hook.require_single_request_cap(_cfg(8))
        message = str(raised.exception)
        self.assertIn("--max-running-requests 1", message)
        self.assertIn("one request at a time", message)

    def test_an_unset_cap_is_refused_too(self):
        """Unset is not "safe by default": the hook resolves it to 256."""
        with self.assertRaises(ValueError):
            deepseek_v4_hook.require_single_request_cap(_cfg(None))

    def test_the_hpu_branch_calls_it(self):
        """The predicate is worthless unwired; pin the call inside the gate.

        The HPU block is the branch a Gaudi serve takes, so the call has to sit
        there rather than after the CUDA and NPU paths.
        """
        source = inspect.getsource(deepseek_v4_hook.validate_deepseek_v41_features)
        hpu_block = source.split("if get_platform().is_hpu:", 1)[1]
        self.assertIn(
            "require_single_request_cap(cfg)",
            hpu_block.split("if cfg.enable_encoder", 1)[0],
        )


if __name__ == "__main__":
    unittest.main()
