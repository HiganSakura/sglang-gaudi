"""The existing-entry diff-guard walk is skipped entirely.

Torch's ``update_diff_guard_managers_for_existing_cache_entries`` walks every
existing cache entry's guard tree, twice, on every insertion, which is
quadratic in the number of entries -- the reason the 40-layer V4.1 capture
stalls for minutes before reaching the device. ``dynamo_guard_compat`` replaces
it with a function that walks nothing.

Pinned here: that no entry is touched whatever the argument's shape, and that
``apply`` is idempotent and reports rather than raises.
"""

from __future__ import annotations

import unittest

from sglang.srt.hardware_backend.hpu import dynamo_guard_compat


class _Manager:
    def __init__(self, name: str, log: list[str]) -> None:
        self._name = name
        self._log = log

    def collect_diff_guard_sources(self):
        self._log.append(f"collect:{self._name}")
        return {self._name}

    def populate_diff_guard_manager(self) -> None:
        self._log.append(f"populate:{self._name}")


class _Entry:
    def __init__(self, name: str, log: list[str], nxt=None) -> None:
        self.guard_manager = _Manager(name, log)
        self.next = nxt


class TestBoundedUpdate(unittest.TestCase):
    def _bounded(self):
        import torch._dynamo.guards as guards

        dynamo_guard_compat.apply()
        return guards.update_diff_guard_managers_for_existing_cache_entries

    def test_no_entry_in_the_chain_is_touched(self):
        bounded = self._bounded()
        log: list[str] = []
        head = _Entry("first", log, _Entry("second", log, _Entry("third", log)))

        self.assertEqual(bounded(head), set())
        self.assertEqual(log, [])

    def test_either_call_convention_is_accepted(self):
        """2.11 passes a linked-chain head, 2.14 passes a list."""
        bounded = self._bounded()
        log: list[str] = []
        self.assertEqual(bounded([_Entry("a", log), _Entry("b", log)]), set())
        self.assertEqual(bounded([]), set())
        self.assertEqual(bounded(None), set())
        self.assertEqual(log, [])

    def test_apply_is_idempotent_and_reports(self):
        first = dynamo_guard_compat.apply()
        second = dynamo_guard_compat.apply()
        self.assertTrue(first == "already applied" or first.startswith("applied"))
        self.assertEqual(second, "already applied")


if __name__ == "__main__":
    unittest.main()
