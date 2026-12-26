"""The disk tier serves a page back: the backend round-trip with this pool's key shapes.

The tier is sglang's `file` HiCache backend, and the only question a *serve* asks it is "does page N exist, and can you give its
bytes back".  This exercises exactly that, with the key shapes the running deployment wrote to `/data/dsv41-hicache` - one
KV anchor plus the five component pools DeepSeek-V4.1 registers (`c1`, `c1_indexer`, `c2`, `c2_indexer`, `swa`) - so a change that
breaks the naming, the hit policy or the read is caught without a model or a device.

Observed on the running serve (SERVING_PERFORMANCE.md 621): per page hash, six files -
``<hash>_-mnt-data-DeepSeek-v4.1-Flash-1017.bin`` and ``<hash>.<component>_-mnt-data-...bin`` for each component.
"""

import os
import tempfile

import torch

from sglang.srt.mem_cache.hicache_storage import (
    HiCacheFile,
    HiCacheStorageConfig,
    HiCacheStorageExtraInfo,
    PoolHitPolicy,
    PoolName,
    PoolTransfer,
)

# The suffix the backend appends: "_" + the model path with its separators joined by "-" - the same shape the running
# deployment wrote to /data/dsv41-hicache.
MODEL = "_-mnt-data-DeepSeek-v4.1-Flash-1017"
COMPONENTS = (
    PoolName("deepseek_v4_c1"),
    PoolName("deepseek_v4_c1_indexer"),
    PoolName("deepseek_v4_c2"),
    PoolName("deepseek_v4_c2_indexer"),
    PoolName("swa"),
)
# The backend stores tensors, one flat page each, which is what the host pool hands it.
PAGE = torch.arange(256, dtype=torch.uint8)


def _backend(directory):
    config = HiCacheStorageConfig(
        tp_rank=0, tp_size=1, pp_rank=0, pp_size=1, attn_cp_rank=0, attn_cp_size=1,
        is_mla_model=True, enable_storage_metrics=False, is_page_first_layout=True,
        model_name="/data/DeepSeek-v4.1-Flash-1017", extra_config=None,
    )
    previous = os.environ.get("SGLANG_HICACHE_FILE_BACKEND_STORAGE_DIR")
    os.environ["SGLANG_HICACHE_FILE_BACKEND_STORAGE_DIR"] = directory
    try:
        return HiCacheFile(config)
    finally:
        if previous is None:
            os.environ.pop("SGLANG_HICACHE_FILE_BACKEND_STORAGE_DIR", None)
        else:
            os.environ["SGLANG_HICACHE_FILE_BACKEND_STORAGE_DIR"] = previous


def _transfers(keys):
    kv = PoolTransfer(name=PoolName.KV, keys=keys)
    extra = [PoolTransfer(name=name, keys=keys, hit_policy=PoolHitPolicy.ALL_PAGES) for name in COMPONENTS]
    return [kv, *extra]


def test_a_written_page_is_found_and_read_back():
    with tempfile.TemporaryDirectory() as directory:
        backend = _backend(directory)
        key = "a" * 64
        assert backend.set(key, PAGE), "a KV page must be written"
        for name in COMPONENTS:
            assert backend.set(f"{key}.{name}", PAGE), name
        # the names on disk are the ones the running serve wrote
        names = sorted(os.listdir(directory))
        assert f"{key}{MODEL}.bin" in names, names
        assert f"{key}.swa{MODEL}.bin" in names, names

        result = backend.batch_exists_v2([key], _transfers([key]), HiCacheStorageExtraInfo())
        assert result.kv_hit_pages == 1, result
        assert all(result.extra_pool_hit_pages.get(str(name)) == 1 for name in COMPONENTS), result

        # The pool reads a page by handing the backend the host page it should fill.
        target = torch.zeros_like(PAGE)
        served = backend.get(key, target)
        assert served is not None and torch.equal(target.cpu(), PAGE), "the read a disk serve needs must fill the page"


def test_a_missing_component_shrinks_the_hit():
    with tempfile.TemporaryDirectory() as directory:
        backend = _backend(directory)
        key = "b" * 64
        backend.set(key, PAGE)
        for name in COMPONENTS:
            backend.set(f"{key}.{name}", PAGE)
        os.remove(os.path.join(directory, f"{key}.swa{MODEL}.bin"))

        result = backend.batch_exists_v2([key], _transfers([key]), HiCacheStorageExtraInfo())
        assert result.kv_hit_pages == 0, "a pool the prefix needs is missing, so no page is usable"
        # A pool with no boundary is omitted from the map rather than reported as zero, which is the same statement: the
        # prefix is not usable, so `kv_hit_pages` is what callers act on.
        assert not result.extra_pool_hit_pages.get(str(PoolName("swa"))), result


def test_the_kv_anchor_alone_is_not_a_hit():
    with tempfile.TemporaryDirectory() as directory:
        backend = _backend(directory)
        key = "c" * 64
        backend.set(key, PAGE)  # the anchor, and no components

        result = backend.batch_exists_v2([key], _transfers([key]), HiCacheStorageExtraInfo())
        assert result.kv_hit_pages == 0, result


def test_a_virtual_anchor_neither_stores_nor_gates():
    """DeepSeek-V4.1's anchor pool has no bytes: the page is the union of its component pools.

    The running deployment wrote zero-length anchor files, existence counted them as pages, and the transfer then read nothing
    and aborted - a stored prefix that never served (SERVING_PERFORMANCE.md 630).  So: an empty page is not written, not
    counted, and does not gate the components.
    """
    with tempfile.TemporaryDirectory() as directory:
        backend = _backend(directory)
        key = "d" * 64
        # the anchor has nothing to store, and writing it must leave no file behind
        assert backend.set(key, torch.empty(0, dtype=torch.uint8)) is True
        assert not os.path.exists(os.path.join(directory, f"{key}{MODEL}.bin")), "an empty page must not be written"

        for name in COMPONENTS:
            backend.set(f"{key}.{name}", PAGE)

        result = backend.batch_exists_v2([key], _transfers([key]), HiCacheStorageExtraInfo())
        assert result.kv_hit_pages == 1, result
        assert all(result.extra_pool_hit_pages.get(str(name)) == 1 for name in COMPONENTS), result


def test_a_preexisting_zero_length_file_is_not_a_page():
    with tempfile.TemporaryDirectory() as directory:
        backend = _backend(directory)
        key = "e" * 64
        open(os.path.join(directory, f"{key}{MODEL}.bin"), "wb").close()  # a leftover empty anchor
        for name in COMPONENTS:
            backend.set(f"{key}.{name}", PAGE)
        result = backend.batch_exists_v2([key], _transfers([key]), HiCacheStorageExtraInfo())
        assert result.kv_hit_pages == 1, "an empty anchor file must not be the only thing making a page look stored"


if __name__ == "__main__":
    test_a_written_page_is_found_and_read_back()
    test_a_missing_component_shrinks_the_hit()
    test_the_kv_anchor_alone_is_not_a_hit()
    test_a_virtual_anchor_neither_stores_nor_gates()
    test_a_preexisting_zero_length_file_is_not_a_page()
    print("test disk serving: 5 passed")
