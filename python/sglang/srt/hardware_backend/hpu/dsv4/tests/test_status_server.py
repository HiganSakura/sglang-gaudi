"""Model-free tests for the DSV4.1 status surface (SERVING_PERFORMANCE.md 587).

What has to hold: the routes read exactly the files the runner publishes, a broken card file becomes an error rather than a
missing card, the totals are sums over the cards (never a second measurement), and the page the routes serve is the one that
polls `/dsv41/status`.  No server, no device.
"""

import json
import tempfile
from pathlib import Path

from sglang.srt.hardware_backend.hpu.dsv4 import status_server


def _card(card: int, *, resident: float, slots: float, per_layer: list[float], kv: dict) -> dict:
    return {
        "card": card,
        "dp_size": 1,
        "experts": {
            "resident": resident,
            "slots": slots,
            "true_rate": 1.0,
            "fetches": 3.0,
            "evictions": 1.0,
            "overflow": 0.0,
            "per_layer": per_layer,
        },
        # Only the tiers given: a card that was not told about a tier omits it, which is what `card_status` does for the
        # host and disk tiers the scheduler does not hold (SERVING_PERFORMANCE.md 596).
        "kv": {tier: {"pages": float(pages), "hits": 0.0} for tier, pages in kv.items()},
        "requests": {"active": 1.0, "tokens": 17.0},
    }


def test_aggregate_sums_the_cards_it_reads():
    with tempfile.TemporaryDirectory() as directory:
        Path(directory, "card1.json").write_text(json.dumps(_card(1, resident=20, slots=40, per_layer=[1.0, 0.0], kv={"vram": 8, "ram": 2})))
        Path(directory, "card0.json").write_text(json.dumps(_card(0, resident=10, slots=40, per_layer=[0.5, 0.5], kv={"vram": 4})))
        payload = status_server.aggregate(directory)

    assert [card["card"] for card in payload["cards"]] == [0, 1], "cards must be ordered, not directory order"
    totals = payload["totals"]
    assert totals["experts_resident"] == 30.0, totals
    assert totals["expert_slots"] == 80.0, totals
    # A tier no card reported is *absent*, not zero: the page renders it as a dash.
    assert totals["kv_pages"] == {"vram": 12.0, "ram": 2.0}, totals["kv_pages"]
    assert "disk" not in totals["kv_pages"]
    assert totals["requests_active"] == 2.0 and totals["request_tokens"] == 34.0, totals
    assert payload["layout"]["cards"] == 2 and payload["layout"]["dp_size"] == 1, payload.get("layout")
    assert payload["errors"] == [], payload["errors"]


def test_a_tier_reported_as_zero_stays_zero():
    """A measured zero is not the same statement as an unreported tier, and the payload keeps them apart."""
    with tempfile.TemporaryDirectory() as directory:
        Path(directory, "card0.json").write_text(
            json.dumps(_card(0, resident=10, slots=40, per_layer=[1.0], kv={"vram": 4, "disk": 0}))
        )
        payload = status_server.aggregate(directory)

    totals = payload["totals"]
    assert totals["kv_pages"] == {"vram": 4.0, "disk": 0.0}, totals["kv_pages"]
    assert "ram" not in totals["kv_pages"], totals["kv_pages"]


def test_a_broken_card_is_an_error_not_a_missing_card():
    with tempfile.TemporaryDirectory() as directory:
        Path(directory, "card0.json").write_text(json.dumps(_card(0, resident=10, slots=40, per_layer=[1.0], kv={})))
        Path(directory, "card1.json").write_text("{ this is not json")
        Path(directory, "card2.json").write_text(json.dumps({"not": "a card"}))
        payload = status_server.aggregate(directory)

    assert len(payload["cards"]) == 1, payload["cards"]
    assert len(payload["errors"]) == 2, payload["errors"]


def test_the_page_polls_the_endpoint_this_module_serves():
    page = status_server.page_path()
    assert page.is_file(), page
    text = page.read_text()
    assert 'fetch("/dsv41/status"' in text, "the page must poll the endpoint /dsv41/status"
    assert "per_layer" in text, "the page must render the per-layer expert heatmap"
    assert "kv_pages" in text, "the page must render the KV pages"


def test_mounting_needs_a_status_directory(monkeypatch=None):
    import os

    previous = os.environ.pop(status_server.STATUS_DIR_ENV, None)
    try:
        assert status_server.register_status_routes(object()) is False, "no directory must mean no routes"
    finally:
        if previous is not None:
            os.environ[status_server.STATUS_DIR_ENV] = previous


if __name__ == "__main__":
    test_aggregate_sums_the_cards_it_reads()
    test_a_tier_reported_as_zero_stays_zero()
    test_a_broken_card_is_an_error_not_a_missing_card()
    test_the_page_polls_the_endpoint_this_module_serves()
    test_mounting_needs_a_status_directory()
    print("test_status_server: 5 passed")
