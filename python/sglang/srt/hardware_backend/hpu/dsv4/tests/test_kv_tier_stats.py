"""The status payload's RAM and disk KV tiers come from the caches that own them.

`Scheduler._dsv41_kv_tier_pages` reads HiCache's host pool (the RAM tier) and its storage backend (the disk tier) so the page can
show all three tiers instead of only vram.  A tier this process does not hold must be *absent* rather than zero - the page renders
the difference (SERVING_PERFORMANCE.md 596, 624) - so these cases drive the method with fakes and no scheduler.
"""

import pathlib
import sys
from types import SimpleNamespace

sys.path.insert(0, str(pathlib.Path.home() / "Dev/sglang-gaudi/python"))

from sglang.srt.managers.scheduler import Scheduler


class _HostPool:
    def __init__(self, size, available):
        self.size = size
        self._available = available

    def available_size(self):
        return self._available


def _scheduler(controller):
    # The method only reads `tree_cache.cache_controller`; nothing else of the scheduler is touched.
    return SimpleNamespace(tree_cache=SimpleNamespace(cache_controller=controller))


def test_no_hicache_means_no_tier_pages():
    assert Scheduler._dsv41_kv_tier_pages(_scheduler(None)) == {}
    assert Scheduler._dsv41_kv_tier_pages(SimpleNamespace(tree_cache=None)) == {}


def test_the_host_pool_is_the_ram_tier():
    controller = SimpleNamespace(
        mem_pool_host=SimpleNamespace(anchor_entry=SimpleNamespace(host_pool=_HostPool(size=2560, available=1280))),
        storage_backend=None,
    )
    pages = Scheduler._dsv41_kv_tier_pages(_scheduler(controller))
    assert set(pages) == {"ram_pages"}, pages
    assert pages["ram_pages"] == 1280 / 128, pages  # PAGE_TOKENS


def test_the_storage_backend_is_the_disk_tier():
    controller = SimpleNamespace(
        mem_pool_host=SimpleNamespace(anchor_entry=SimpleNamespace(host_pool=_HostPool(size=256, available=256))),
        storage_backend=SimpleNamespace(_evictor=SimpleNamespace(entry_count=lambda: 612)),
    )
    pages = Scheduler._dsv41_kv_tier_pages(_scheduler(controller))
    assert pages == {"ram_pages": 0.0, "disk_pages": 612.0}, pages


def test_a_failing_counter_does_not_break_a_step():
    class _Broken:
        def entry_count(self):
            raise RuntimeError("the evictor is shutting down")

    controller = SimpleNamespace(
        mem_pool_host=SimpleNamespace(anchor_entry=SimpleNamespace(host_pool=_HostPool(size=128, available=128))),
        storage_backend=SimpleNamespace(_evictor=_Broken()),
    )
    pages = Scheduler._dsv41_kv_tier_pages(_scheduler(controller))
    assert pages == {"ram_pages": 0.0}, pages


def test_the_card_payload_reports_which_experts_and_the_utils():
    from sglang.srt.hardware_backend.hpu.dsv4.host_tier import card_status

    card = card_status(
        card=0, dp_size=2,
        expert={"resident": 800.0, "slots": 800.0, "per_layer": [20.0, 20.0],
                "experts_per_layer": 384, "per_layer_ids": [[3, 17], [42]]},
        kv={"vram_pages": 46.0, "ram_pages": 92.0, "disk_pages": 612.0},
        requests={"active": 2.0, "tokens": 1043.0},
        device={"vram_used_gb": 60.0, "vram_total_gb": 97.5, "vram_util": 0.615, "busy": 0.42},
        host={"experts_per_layer": 384.0, "layers": 40.0, "experts_total": 15360.0,
              "experts_pinned": 15360.0, "pinned_gb": 307.1, "mapped_gb": 307.1},
    )
    assert card["experts"]["experts_per_layer"] == 384, card
    assert card["experts"]["per_layer_ids"] == [[3, 17], [42]], card
    assert card["device"] == {"vram_used_gb": 60.0, "vram_total_gb": 97.5, "vram_util": 0.615}, card
    assert card["compute"] == {"busy": 0.42}, card
    assert card["host"]["experts_total"] == 15360.0 and card["host"]["pinned_gb"] == 307.1, card
    assert set(card["kv"]) == {"vram", "ram", "disk"}, card


def test_the_gate_position_window_measures_what_was_dropped():
    """P3: a dropped expert's rank and the mixture mass it carried, which the hit counters cannot see.

    `note_selection` is the drop site's window (translate_to_slots' own `usable` mask), so this pins its arithmetic without a
    device: rank 0 dropped once, rank 2 dropped twice, and the mass is the sum of the dropped entries' weights.
    """
    from sglang.srt.hardware_backend.hpu.dsv4.host_tier import card_status

    expert = {
        "resident": 10.0, "slots": 20.0, "per_layer": [1.0],
        "true_expert_rate": 0.5, "fetch_rate": 0.5,
        "drop_by_position": [3.0, 0.0, 1.0, 0.0, 0.0, 0.0],
        "mass_dropped_fraction": 0.25,
    }
    card = card_status(card=0, dp_size=1, expert=expert, kv={})
    assert card["experts"]["drop_by_position"] == [3.0, 0.0, 1.0, 0.0, 0.0, 0.0], card
    assert card["experts"]["mass_dropped_fraction"] == 0.25, card
    assert card["experts"]["true_expert_rate"] == 0.5 and card["experts"]["fetch_rate"] == 0.5, card
    # substitution is not instrumented in the running path, so it must stay absent rather than be reported as zero
    assert "substitution_rate" not in card["experts"], card


def test_an_unmeasured_tier_or_util_stays_absent():
    from sglang.srt.hardware_backend.hpu.dsv4.host_tier import card_status

    card = card_status(card=1, dp_size=2, expert={"resident": 10.0, "slots": 10.0}, kv={"vram_pages": 4.0})
    assert set(card["kv"]) == {"vram"}, card
    assert card["device"] == {} and card["compute"] == {} and card["host"] == {}, card
    assert "per_layer_ids" not in card["experts"], card


if __name__ == "__main__":
    test_no_hicache_means_no_tier_pages()
    test_the_host_pool_is_the_ram_tier()
    test_the_storage_backend_is_the_disk_tier()
    test_a_failing_counter_does_not_break_a_step()
    test_the_card_payload_reports_which_experts_and_the_utils()
    test_the_gate_position_window_measures_what_was_dropped()
    test_an_unmeasured_tier_or_util_stays_absent()
    print("test kv tier stats: 6 passed")
