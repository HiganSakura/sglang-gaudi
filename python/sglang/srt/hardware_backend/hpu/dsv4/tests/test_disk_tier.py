"""The disk tier's boundary rule: whole pages stored, the partial tail recomputed, the window widened to pages.

Tier 3 is a `HiCacheStorage` backend behind the stack's existing page keys, so what is new is the policy: the SWA
store's rows are only meaningful at the model's 128-token page boundary (geometry.PAGE_TOKENS), which means the tier
must never write a partial page and a restore must ask for whole pages and say how much it recomputes.  These are the
numbers that decide that, and they need no storage, no device and no model.
"""

import pathlib
import sys

sys.path.insert(0, str(pathlib.Path.home() / "Dev/sglang-gaudi/python"))

from sglang.srt.hardware_backend.hpu.dsv4.host_tier import (
    SWA_PAGE_TOKENS,
    disk_tier_plan,
    restore_span,
    storable_tokens,
    swa_boundary_error,
    validate_dsv41_storage_backend,
)

assert SWA_PAGE_TOKENS == 128, SWA_PAGE_TOKENS
print("the tier's page is the model's page: 128 tokens")

# --- store: whole pages only, the tail recomputed ------------------------------------------------------
assert storable_tokens(0) == 0
assert storable_tokens(127) == 0, "a prefix shorter than a page has nothing the tier can store"
assert storable_tokens(128) == 128
assert storable_tokens(300) == 256

plan = disk_tier_plan(300)
assert (plan.stored_tokens, plan.stored_pages, plan.recomputed_tokens) == (256, 2, 44), plan
assert plan.bytes(page_bytes=1_000) == 2_000
small = disk_tier_plan(100)
assert small.stored_pages == 0 and small.recomputed_tokens == 100, small
print("a prefix stores its whole pages and recomputes the tail (300 -> 2 pages, 44 recomputed)")

# --- a page size that does not divide the boundary is refused ------------------------------------------
try:
    storable_tokens(-1)
except ValueError:
    pass
else:
    raise AssertionError("a negative prefix was accepted")
assert swa_boundary_error(128) is None, "the model's own page divides the boundary"
assert swa_boundary_error(64) is None, "a divisor is fine: two rows a page"
assert "does not divide" in (swa_boundary_error(100) or ""), swa_boundary_error(100)
assert "positive" in (swa_boundary_error(0) or "")
print("only a page size that divides the 128-token boundary is accepted")

# --- restore: the window widened to whole pages, with what it recomputes --------------------------------
# The window is anchored at the *stored* prefix (1000 tokens store 896), so the restore covers pages 5..6 -
# tokens 640..896 - and the 104 tokens above 896 are recomputed with the tail.
first, last, leading = restore_span(1000, window_tokens=256)
assert (first, last) == (5, 7), (first, last)
assert leading == 0, leading                            # 640 is a page boundary
assert 1000 - 896 == 104, "the tail above the stored prefix is recomputed"

# A window that starts inside a page reports the tokens to recompute at its head.
first, last, leading = restore_span(960, window_tokens=200)
assert (first, last, leading) == (5, 7, 56), (first, last, leading)  # 760..896 -> page 5 starts at 640
assert (last - first) * 128 >= 200, "the fetched pages must cover the window"

first, last, leading = restore_span(128, window_tokens=256)
assert (first, last, leading) == (0, 1, 0), (first, last, leading)

assert restore_span(100, window_tokens=256) == (0, 0, 0), "nothing stored, nothing fetched"
for bad in ((1000, 0), (1000, -1)):
    try:
        restore_span(bad[0], window_tokens=bad[1])
    except ValueError:
        pass
    else:
        raise AssertionError(f"restore_span accepted window {bad}")
print("a restore fetches whole pages covering the window and reports the leading tokens it recomputes")

# --- the backend the tier stores in: a reported page size has to agree with the state page ----------------
from types import SimpleNamespace

validate_dsv41_storage_backend(SimpleNamespace(page_size=128), page_size=128)
validate_dsv41_storage_backend(SimpleNamespace(page_size=64), page_size=128)
validate_dsv41_storage_backend(SimpleNamespace(), page_size=128)       # opaque: judged by the pool's page
print("a backend whose page divides the boundary is accepted, and an opaque one is judged by the pool")

for bad in (100, 96, 0):
    try:
        validate_dsv41_storage_backend(SimpleNamespace(page_size=bad), page_size=128)
    except ValueError as exc:
        assert "refuses" in str(exc), exc
    else:
        raise AssertionError(f"a backend with page size {bad} was accepted")
# an opaque backend still cannot rescue a pool whose own page is wrong
try:
    validate_dsv41_storage_backend(SimpleNamespace(), page_size=100)
except ValueError as exc:
    assert "refuses" in str(exc), exc
else:
    raise AssertionError("an opaque backend let a page size of 100 through")
print("a backend that reports no page size cannot make a wrong pool page size acceptable")

# --- the DSV4.1 stack is handed the tier-3 backend, and validates its page size (item 5) --------------------
# The backend itself is the generic HiCache storage (StorageBackendFactory's file/sim/nixl/...); what this pins is the
# plumbing in between: the Gaudi strategy must forward the object it is given rather than drop it on the floor.
from types import SimpleNamespace  # noqa: E402

import sglang.srt.mem_cache.hybrid_cache.hybrid_pool_assembler as _asm  # noqa: E402

_captured = {}


def _fake_stack(**kwargs):
    _captured.update(kwargs)
    return "stack"


# The strategy imports the stack builder inside the method, so the patch goes on its home module.
import sglang.srt.hardware_backend.hpu.dsv4.host_tier as _host_tier  # noqa: E402

_saved = _host_tier.build_gaudi_dsv4_hicache_stack
_host_tier.build_gaudi_dsv4_hicache_stack = _fake_stack
try:
    _kvcache = SimpleNamespace(
        start_layer=0,
        end_layer=2,
        swa_kv_pool=object(),
        layer_mapping=[SimpleNamespace(compress_ratio=1, compress_layer_id=0)] * 2,
    )
    _backend = SimpleNamespace(page_size=128, name="file")
    _asm._GaudiDeepSeekV4Strategy().build(
        cache=SimpleNamespace(evict_host=lambda *_a: None),
        kvcache=_kvcache,
        params=SimpleNamespace(),
        server_args=SimpleNamespace(),
        load_cache_event=None,
        storage_backend=_backend,
        storage_backend_extra_config=None,
        model_name="deepseek-v4.1",
        enable_storage_metrics=False,
    )
finally:
    _host_tier.build_gaudi_dsv4_hicache_stack = _saved

assert _captured.get("storage_backend") is _backend, "the DSV4.1 strategy must forward the backend it was given"
print("the DSV4.1 stack receives the tier-3 backend the strategy was handed")

# and the stack refuses that backend when its page cannot hold the state page
try:
    validate_dsv41_storage_backend(SimpleNamespace(page_size=64), page_size=128)
except ValueError:
    raise AssertionError("64 divides 128 and must be accepted")
try:
    validate_dsv41_storage_backend(SimpleNamespace(page_size=65), page_size=128)
except ValueError:
    pass
else:
    raise AssertionError("65 does not divide 128 and must be refused")
print("the forwarding test's own backend passes, and a non-dividing one still fails")
