"""The status contract: one card's payload, its Prometheus lines, and the proxy's merge.

The UI and the scrape have to agree, so both are built from the same numbers - ``host_tier.card_status`` and
``host_tier.prometheus_lines`` take a store's ``stats()`` and the KV tier counts and produce the two renderings, and
``proxy.merge_status`` is the aggregate the page polls.  Nothing here needs a device, a model or a server: the
payloads are plain numbers, which is the point of testing them.
"""

import os
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path.home() / "Dev/sglang-gaudi/python"))
# The proxy and host_tier both import torch-backed modules; eager mode and a brace-free recipe path as elsewhere.
os.environ["PT_HPU_RECIPE_CACHE_CONFIG"] = "/tmp/hpu_test_recipes,false,16384,false"
os.environ.setdefault("PT_HPU_LAZY_MODE", "0")

from sglang.srt.disaggregation.hpu_state.proxy import build_app, merge_status
from sglang.srt.hardware_backend.hpu.dsv4.host_tier import (
    card_status,
    prometheus_lines,
    Dsv41StatusCollector,
    publish_card_status,
    read_status,
    read_status_dir,
    write_status,
)

EXPERT = {"resident": 3600.0, "slots": 15360.0, "true_rate": 0.95, "fetches": 41.0,
          "evictions": 38.0, "overflow": 1.0, "per_layer": [90.0] * 40}
KV = {"vram_pages": 100.0, "ram_pages": 700.0, "disk_pages": 3000.0,
      "vram_hits": 900.0, "ram_hits": 120.0, "disk_hits": 30.0}

# --- one card's payload ---------------------------------------------------------------------------------
card = card_status(card=3, dp_size=8, expert=EXPERT, kv=KV, requests={"active": 4.0, "tokens": 512.0})
assert card["card"] == 3 and card["dp_size"] == 8
assert card["experts"]["resident"] == 3600.0 and card["experts"]["slots"] == 15360.0
assert len(card["experts"]["per_layer"]) == 40, "the heatmap needs one value a layer"
assert card["kv"]["vram"] == {"pages": 100.0, "hits": 900.0}
assert card["kv"]["disk"] == {"pages": 3000.0, "hits": 30.0}
assert card["requests"] == {"active": 4.0, "tokens": 512.0}
print("a card's status carries the expert cache (with per-layer residency), the three KV tiers and the requests")

# an empty store yields zeros for the experts, and a KV tier nobody measured is absent rather than zero: the page renders
# the difference, and a tier the scheduler does not hold must not claim to be empty (SERVING_PERFORMANCE.md 596).
empty = card_status(card=0, dp_size=1, expert={}, kv={})
assert empty["experts"]["resident"] == 0.0 and empty["experts"]["slots"] == 0.0
assert empty["kv"] == {}, empty["kv"]
partial = card_status(card=0, dp_size=1, expert={}, kv={"vram_pages": 4.0, "vram_hits": 0.0})
assert partial["kv"] == {"vram": {"pages": 4.0, "hits": 0.0}}, partial["kv"]
print("an empty store yields zeros, and an unmeasured KV tier is absent rather than zero")

# --- the same numbers as Prometheus text --------------------------------------------------------------
lines = prometheus_lines(card=3, expert=EXPERT, kv=KV, requests={"active": 4.0, "tokens": 512.0})
assert 'dsv41_expert_resident{card="3"} 3600.0' in lines
assert 'dsv41_expert_true_rate{card="3"} 0.95' in lines
assert 'dsv41_expert_fetches_total{card="3"} 41.0' in lines
assert 'dsv41_kv_pages{card="3",tier="disk"} 3000.0' in lines
assert 'dsv41_kv_hits_total{card="3",tier="vram"} 900.0' in lines
assert 'dsv41_requests_active{card="3"} 4.0' in lines
per_layer = [line for line in lines if 'layer="' in line]
assert len(per_layer) == 40, f"one series a layer, got {len(per_layer)}"
assert any(line.startswith("# TYPE dsv41_expert_resident gauge") for line in lines)
print("the scrape shows the same numbers the page does, one series per layer, with HELP/TYPE lines")

# --- the merge the page polls ---------------------------------------------------------------------------
merged = merge_status([card, card_status(card=1, dp_size=8, expert=EXPERT, kv=KV)], errors=["decode: timeout"])
assert [entry["card"] for entry in merged["cards"]] == [1, 3], "cards come back in order"
assert merged["layout"] == {"dp_size": 8, "cards": 2}
assert merged["totals"]["experts_resident"] == 7200.0
assert merged["totals"]["kv_pages"] == {"vram": 200.0, "ram": 1400.0, "disk": 6000.0}
assert merged["totals"]["requests_active"] == 4.0
assert merged["errors"] == ["decode: timeout"], "an unreadable instance is reported, not dropped"
print("the merge orders the cards, sums the totals and keeps the instances it could not read")

# --- the proxy registers the status routes ahead of the catch-all --------------------------------------
app = build_app(prefill="http://127.0.0.1:1", decode="http://127.0.0.1:2", bootstrap_port=8998,
                status_dir="/tmp/dsv41-status")
resources = [getattr(route, "resource", None) for route in app.router.routes()]
paths = [resource.canonical for resource in resources if resource is not None]
assert "/dsv41/status" in paths and "/dsv41/" in paths, paths
assert paths.index("/dsv41/status") < len(paths) - 1, paths
assert "tail" in paths[-1], f"the passthrough must be registered last, got {paths[-1]!r}"
assert app["status_dir"] == "/tmp/dsv41-status"
print("the proxy serves /dsv41/status and /dsv41/ ahead of the passthrough, with the directory it reads")

# --- the page exists and talks to the endpoint it is served with ----------------------------------------
ui_dir = pathlib.Path("python/sglang/srt/disaggregation/hpu_state/ui")
ui = ui_dir / "status.html"
assert ui.exists(), ui
text = ui.read_text()
assert '/dsv41/status' in text, "the page must poll the aggregate it is served beside"
assert "./vendor/" in text, "the page must import its vendored Solid, not a CDN"
assert "esm.sh" not in text and "http://" not in text and "https://" not in text, (
    "the page must not reach the network: an air-gapped Gaudi host still has to render it")
print("the page polls /dsv41/status and imports vendored Solid, with no network dependency")

# --- the vendored bundle is self-contained and shares one reactive core -------------------------------
import re

vendor = sorted((ui_dir / "vendor").glob("*.mjs"))
assert {p.name for p in vendor} == {"solid-js.mjs", "web.mjs", "html.mjs"}, [p.name for p in vendor]
for path in vendor:
    specifiers = set(re.findall(r'from"([^"]+)"', path.read_text()))
    assert all(spec.startswith("./") for spec in specifiers), (path.name, specifiers)
    assert path.stat().st_size > 8_000, (path.name, path.stat().st_size)
print("the vendored bundle is three files, all imports relative, one shared core")

# Three separate esm.sh bundles each inline their own reactive core, and then signals created by one are invisible to
# the other's render - which is what the first page did.  The imports below are the invariant that prevents it.
web = (ui_dir / "vendor" / "web.mjs").read_text()
assert 'from"./solid-js.mjs"' in web, "web.mjs must import the shared core"
assert (ui_dir / "vendor" / "html.mjs").read_text().count('from"./web.mjs"') == 1
print("web.mjs resolves the same core the page's signals come from")

# --- the transport: a card publishes atomically, and a stale file is not a status ------------------------
import tempfile
import time

with tempfile.TemporaryDirectory() as directory:
    path = f"{directory}/card3.json"
    assert read_status(path) is None, "a missing file is not a status"
    write_status(path, card)
    again = read_status(path)
    assert again is not None and again["card"] == 3 and again["experts"]["resident"] == 3600.0
    assert read_status(path, stale_after_s=None) is not None, "no staleness check when none is asked for"
    assert read_status(path, stale_after_s=1.0, now=time.time() + 100) is None, "an old file must not count"
    print("a published status round-trips, and a file older than the window is refused")

    # two cards, one of them stale: the fresh one is reported and the stale one is named in errors
    write_status(f"{directory}/card1.json", card_status(card=1, dp_size=8, expert=EXPERT, kv=KV))
    write_status(f"{directory}/card3.json", card)
    old = time.time() + 100
    cards, errors = read_status_dir(directory, stale_after_s=50.0, now=old)
    assert cards == [], "both files are older than the window at that clock"
    assert len(errors) == 2, errors
    cards, errors = read_status_dir(directory, stale_after_s=50.0)
    assert [entry["card"] for entry in cards] == [1, 3], cards
    assert errors == [], errors
    print("the directory yields the cards in order, and stale files are named rather than omitted")

    assert read_status_dir(f"{directory}/absent") == ([], [f"status directory {directory}/absent does not exist"])
    print("a missing directory is reported as an error, not an empty layout")

# --- the producer hook: the runner publishes from the store it holds -------------------------------------
class _FakeStore:
    """The slice of ExpertPageStore the publisher reads: its totals and its per-layer residency."""

    def stats(self):
        return {"resident": 96.0, "slots": 384.0, "true_rate": 0.97, "fetches": 7.0,
                "evictions": 5.0, "overflow": 0.0, "per_layer": [0.0]}

    def per_layer(self):
        return [3, 3, 2, 1]  # a list, as a device tensor's .tolist() would be


with tempfile.TemporaryDirectory() as directory:
    path = publish_card_status(
        directory, card=5, dp_size=8, expert_store=_FakeStore(),
        kv={"vram_pages": 10.0, "disk_pages": 40.0}, requests={"active": 2.0, "tokens": 300.0},
    )
    assert path.name == "card5.json", path.name
    published = read_status(directory + "/card5.json")
    assert published["card"] == 5 and published["dp_size"] == 8
    assert published["experts"]["resident"] == 96.0 and published["experts"]["true_rate"] == 0.97
    assert published["experts"]["per_layer"] == [3.0, 3.0, 2.0, 1.0], published["experts"]["per_layer"]
    assert published["kv"]["vram"]["pages"] == 10.0 and published["kv"]["disk"]["pages"] == 40.0
    assert published["requests"] == {"active": 2.0, "tokens": 300.0}
    print("the runner's publish is one call: the store's own numbers, per layer, in card<N>.json")

    # a second publish replaces the first, so the page never reads a half-written payload
    publish_card_status(directory, card=5, dp_size=8, expert_store=_FakeStore(), requests={"active": 9.0})
    assert read_status(directory + "/card5.json")["requests"]["active"] == 9.0
    print("a re-publish replaces the file atomically")

    # a caller that holds only numbers can publish too, and a caller with neither is refused
    publish_card_status(directory, card=6, dp_size=8, expert={"resident": 1.0, "slots": 2.0})
    assert read_status(directory + "/card6.json")["experts"]["resident"] == 1.0
    try:
        publish_card_status(directory, card=7, dp_size=8)
    except ValueError:
        pass
    else:
        raise AssertionError("a publish with no store and no numbers was accepted")
    print("a dict-only caller publishes, and a caller with nothing is refused")

# --- the collector: the same numbers as prometheus families, read at scrape time ---------------------------
from prometheus_client import CollectorRegistry  # noqa: E402

from sglang.srt.hardware_backend.hpu.dsv4.host_tier import register_dsv41_metrics  # noqa: E402

seen = {"calls": 0}


def source():
    seen["calls"] += 1
    return [card_status(card=1, dp_size=2, expert=EXPERT, kv=KV, requests={"active": 2.0, "tokens": 64.0}),
            card_status(card=0, dp_size=2, expert=EXPERT, kv=KV)]


registry = CollectorRegistry()
register_dsv41_metrics(registry, source)
families = {family.name: family for family in Dsv41StatusCollector(source).collect()}
assert {"dsv41_expert_resident", "dsv41_expert_slots", "dsv41_expert_true_rate", "dsv41_expert_fetches_total",
        "dsv41_expert_resident_layer", "dsv41_kv_pages", "dsv41_kv_hits_total", "dsv41_requests_active",
        "dsv41_request_tokens"} <= set(families), sorted(families)
assert families["dsv41_expert_resident"].samples[0].value == 3600.0
assert families["dsv41_expert_resident"].samples[0].labels == {"card": "1"}
layers = [sample for sample in families["dsv41_expert_resident_layer"].samples if sample.labels["card"] == "1"]
assert len(layers) == 40, len(layers)
tiers = {sample.labels["tier"] for sample in families["dsv41_kv_pages"].samples}
assert tiers == {"vram", "ram", "disk"}, tiers
print("the collector renders the status as metric families: per card, per layer, per KV tier")

# a registered collector is what /metrics scrapes, and it reads the source at scrape time
before = seen["calls"]
text = registry.get_sample_value("dsv41_expert_slots", {"card": "1"})
assert text == 15360.0, text
assert seen["calls"] > before, "the collector must read the source when scraped, not when registered"
print("the registered collector is scraped through the registry and reads the source at scrape time")

# --- the registration: /metrics carries the dsv41 families only when a status directory is configured ----------
from prometheus_client import CollectorRegistry as _Registry  # noqa: E402

from sglang.srt.utils.common import register_dsv41_metrics_collector  # noqa: E402

os.environ.pop("SGLANG_HPU_DSV41_STATUS_DIR", None)
empty_registry = _Registry()
register_dsv41_metrics_collector(empty_registry)
assert empty_registry.get_sample_value("dsv41_expert_slots", {"card": "0"}) is None
print("with no status directory nothing is registered: no dsv41 series, not a row of zeros")

with tempfile.TemporaryDirectory() as directory:
    write_status(f"{directory}/card0.json",
                 card_status(card=0, dp_size=1, expert=EXPERT, kv=KV, requests={"active": 1.0, "tokens": 10.0}))
    os.environ["SGLANG_HPU_DSV41_STATUS_DIR"] = directory
    try:
        wired = _Registry()
        register_dsv41_metrics_collector(wired)
        assert wired.get_sample_value("dsv41_expert_slots", {"card": "0"}) == 15360.0
        assert wired.get_sample_value("dsv41_kv_pages", {"card": "0", "tier": "disk"}) == 3000.0
        assert wired.get_sample_value("dsv41_requests_active", {"card": "0"}) == 1.0
        print("with a directory the registry carries the card's numbers through a scrape")
    finally:
        os.environ.pop("SGLANG_HPU_DSV41_STATUS_DIR", None)
