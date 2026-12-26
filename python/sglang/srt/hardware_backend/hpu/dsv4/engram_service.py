"""The engram table service: the raw checkpoint's engram tables, resident once in sealed shared memory.

Every first-stage rank used to copy its share of a layer's table twice at boot - a host parameter filled from the raw
checkpoint (~60 s) and the device producer's private populated mapping (~2 min) - 194 GB a rank that died with the
process and pushed the weight shards out of the page cache, so the next boot read them from disk again
(SERVING_PERFORMANCE.md 487).  This process holds each engram layer's full table (fp8 rows, then e8m0 scales) in a
memfd sealed against growing and shrinking, and publishes ``{pid, fd}`` per layer; a rank maps ``/proc/<pid>/fd/<fd>``
read-only for the host gather and hands the same memfd to the TP2 bridge's ``DeviceEngramProducer`` in its shared
mode, which requires exactly such a sealed tmpfs descriptor.  Nothing is copied at boot, and the tables stay while the
service lives.

Run once per host::

    python -m sglang.srt.hardware_backend.hpu.dsv4.engram_service --raw /data/DeepSeek-v4.1-Flash-1017 \
        --out /data/dsv41-1017/engram-service.json

and point the server at the file with ``SGLANG_HPU_DSV41_ENGRAM_SERVICE``.
"""
from __future__ import annotations

import argparse
import errno
import fcntl
import json
import logging
import mmap
import os
import signal
import struct
import sys
import time
from dataclasses import dataclass
from pathlib import Path

logger = logging.getLogger(__name__)

# Linux's memfd seal constants; this Python build's fcntl module lacks them.
F_ADD_SEALS = getattr(fcntl, "F_ADD_SEALS", 1033)
F_GET_SEALS = getattr(fcntl, "F_GET_SEALS", 1034)
SEALS = getattr(fcntl, "F_SEAL_SEAL", 1) | getattr(fcntl, "F_SEAL_SHRINK", 2) | getattr(fcntl, "F_SEAL_GROW", 4)
CHUNK = 256 << 20
# Each region starts on a 2 MiB boundary so that, with transparent huge pages allowed for shared memory
# (``/sys/kernel/mm/transparent_hugepage/shmem_enabled`` = advise), the tables sit on huge pages and a rank's device
# mapping pins 2 MiB pages instead of 4 KiB ones (~60 s a layer otherwise).
ALIGN = 2 << 20
MADV_HUGEPAGE = getattr(mmap, "MADV_HUGEPAGE", 14)
# Linux 6.1+: collapse a range into huge pages synchronously, where the fill's MADV_HUGEPAGE is only a hint (a fill on
# fragmented memory left ~15% of a table on 4 KiB pages, and the driver then maps the whole range at 4 KiB).
MADV_COLLAPSE = getattr(mmap, "MADV_COLLAPSE", 25)


def _aligned(size: int) -> int:
    return -(-size // ALIGN) * ALIGN


def _header(path: Path) -> tuple[int, dict]:
    with open(path, "rb") as handle:
        size = struct.unpack("<Q", handle.read(8))[0]
        return 8 + size, json.loads(handle.read(size))


def _extent(root: Path, index: dict, name: str) -> tuple[Path, int, int, list]:
    """(file, absolute offset, bytes, shape) of checkpoint tensor ``name``."""
    path = root / index[name]
    base, header = _header(path)
    entry = header[name]
    begin, end = entry["data_offsets"]
    return path, base + begin, end - begin, entry["shape"]


def _identity(path: Path) -> dict:
    stat = path.stat()
    return {"size": stat.st_size, "mtime_ns": stat.st_mtime_ns, "inode": stat.st_ino}


def _fill(memfd: int, offset: int, source: Path, source_offset: int, count: int) -> None:
    """Read ``count`` bytes of ``source`` into the memfd at ``offset``, through a window of the mapping."""
    with open(source, "rb", buffering=0) as handle, mmap.mmap(memfd, offset + count, flags=mmap.MAP_SHARED) as window:
        try:
            window.madvise(MADV_HUGEPAGE)
        except OSError as error:
            logger.info("madvise(MADV_HUGEPAGE) refused (%s); the pages stay small", error)
        handle.seek(source_offset)
        view = memoryview(window)
        done = 0
        started = time.time()
        try:
            while done < count:
                step = min(CHUNK, count - done)
                got = handle.readinto(view[offset + done : offset + done + step])
                if not got:
                    raise RuntimeError(f"short read of {source} at {source_offset + done}")
                done += got
        finally:
            view.release()  # the mapping cannot close while a view of it is exported
        logger.info("filled %.1f GiB from %s in %.0f s", count / 2**30, source.name, time.time() - started)


def _pmd_mapped_bytes() -> int:
    """This process's huge-page-mapped bytes of shared memory: with every 2 MiB of one table touched, its huge part."""
    total = 0
    for line in open("/proc/self/smaps"):
        if line.startswith("ShmemPmdMapped:"):
            total += int(line.split()[1]) * 1024
    return total


def _libc():
    import ctypes

    libc = ctypes.CDLL("libc.so.6", use_errno=True)
    libc.mmap.restype = ctypes.c_void_p
    libc.mmap.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_long]
    libc.munmap.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
    libc.madvise.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int]
    return libc


def collapse_huge(memfd: int, total: int, label: str) -> None:
    """Put the whole table on 2 MiB pages, or raise: a device maps it at 2 MiB only when every page is huge."""
    import ctypes

    libc = _libc()
    prot_rw, map_shared, map_private, map_anonymous, map_fixed, map_noreserve = 3, 0x01, 0x02, 0x20, 0x10, 0x4000
    started = time.time()
    # A shmem range collapses only where the address and the file offset agree modulo 2 MiB (EINVAL otherwise), and
    # mmap's own choice of address is not aligned: map at an aligned address inside a reservation one page larger.
    reserved = libc.mmap(None, total + ALIGN, 0, map_private | map_anonymous | map_noreserve, -1, 0)
    if reserved in (None, ctypes.c_void_p(-1).value):
        raise OSError(ctypes.get_errno(), f"{label}: cannot reserve {total} bytes")
    base = (reserved + ALIGN - 1) // ALIGN * ALIGN
    try:
        if libc.mmap(base, total, prot_rw, map_shared | map_fixed, memfd, 0) != base:
            raise OSError(ctypes.get_errno(), f"{label}: cannot map the table")
        if libc.madvise(base, total, MADV_HUGEPAGE) != 0:
            raise OSError(ctypes.get_errno(), f"{label}: MADV_HUGEPAGE failed")
        # A pass can leave blocks small (a first pass on layer 14 left 0.8 of 94 GiB); passes repeat until none is.
        for _ in range(3):
            # One huge page at a time: the kernel answers EINVAL for blocks it will not or need not collapse (already
            # huge among them), so the check below is the verdict; ENOMEM/EAGAIN get a compaction and a retry.
            failures: dict = {}
            for offset in range(0, total, ALIGN):
                for attempt in range(2):
                    if libc.madvise(base + offset, ALIGN, MADV_COLLAPSE) == 0:
                        break
                    error = ctypes.get_errno()
                    if attempt == 1 or error not in (errno.ENOMEM, errno.EAGAIN):
                        failures[error] = failures.get(error, 0) + 1
                        break
                    try:
                        with open("/proc/sys/vm/compact_memory", "w") as compact:
                            compact.write("1")
                    except PermissionError:
                        pass
            if failures:
                logger.info("%s: MADV_COLLAPSE refused %s blocks (errno: count)", label, failures)
            touch = (ctypes.c_char * total).from_address(base)
            for offset in range(0, total, ALIGN):
                touch[offset]
            huge = _pmd_mapped_bytes()
            if huge == total:
                break
    finally:
        libc.munmap(reserved, total + ALIGN)
    if huge != total:
        raise RuntimeError(f"{label}: {huge} of {total} bytes on huge pages after MADV_COLLAPSE")
    logger.info("%s: %.1f GiB on huge pages (%.0f s)", label, total / 2**30, time.time() - started)


def collapse_published(published: str) -> None:
    """Collapse a running service's tables in place; run while no server has them mapped to a device."""
    record = json.loads(Path(published).read_text())
    for layer, entry in record["layers"].items():
        fd = os.open(f"/proc/{record['pid']}/fd/{entry['fd']}", os.O_RDWR | os.O_CLOEXEC)
        try:
            collapse_huge(fd, int(entry["total_bytes"]), f"layer {layer}")
        finally:
            os.close(fd)


def serve(raw: Path, out: Path) -> None:
    if out.exists():
        previous = json.loads(out.read_text())
        if Path(f"/proc/{previous['pid']}").exists():
            logger.info("engram service already running as pid %d (%s); nothing to do", previous["pid"], out)
            return
    index = json.loads((raw / "model.safetensors.index.json").read_text())["weight_map"]
    layers = sorted(
        int(name.split(".")[1]) for name in index if name.startswith("layers.") and name.endswith(".engram.embed.weight")
    )
    if not layers:
        raise RuntimeError(f"{raw} has no engram tables")
    published = {"pid": os.getpid(), "raw": str(raw), "layers": {}}
    for layer in layers:
        w_file, w_offset, w_bytes, w_shape = _extent(raw, index, f"layers.{layer}.engram.embed.weight")
        s_file, s_offset, s_bytes, s_shape = _extent(raw, index, f"layers.{layer}.engram.embed.scale")
        rows, dim = int(w_shape[0]), int(w_shape[1])
        if s_shape[0] != rows or w_bytes != rows * dim or s_bytes != rows * s_shape[1]:
            raise RuntimeError(f"layer {layer}: engram table geometry {w_shape} / {s_shape} is not the fp8 + e8m0 layout")
        fd = os.memfd_create(f"sglang_engram_{layer}", os.MFD_ALLOW_SEALING | os.MFD_CLOEXEC)
        scale_at = _aligned(w_bytes)
        total = _aligned(scale_at + s_bytes)
        os.ftruncate(fd, total)
        _fill(fd, 0, w_file, w_offset, w_bytes)
        _fill(fd, scale_at, s_file, s_offset, s_bytes)
        collapse_huge(fd, total, f"layer {layer}")
        fcntl.fcntl(fd, F_ADD_SEALS, SEALS)
        published["layers"][str(layer)] = {
            "fd": fd,
            "rows": rows,
            "dim": dim,
            "scale_cols": int(s_shape[1]),
            "weight_bytes": w_bytes,
            "scale_bytes": s_bytes,
            "scale_offset": scale_at,
            "total_bytes": total,
            "source": {"weight": [str(w_file), w_offset], "scale": [str(s_file), s_offset], "identity": _identity(w_file)},
        }
        logger.info("layer %d: %d rows x %d resident in memfd %d (%.1f GiB)", layer, rows, dim, fd, (w_bytes + s_bytes) / 2**30)
    tmp = out.with_suffix(".tmp")
    tmp.write_text(json.dumps(published, indent=1))
    os.replace(tmp, out)
    logger.info("published %s; serving until terminated", out)
    stop = []
    signal.signal(signal.SIGTERM, lambda *_: stop.append(True))
    signal.signal(signal.SIGINT, lambda *_: stop.append(True))
    while not stop:
        signal.pause()
    out.unlink(missing_ok=True)


@dataclass(frozen=True)
class ServiceTable:
    """One layer's table as the service publishes it; ``path`` is the memfd's /proc path, ``fd`` an open descriptor."""

    path: str
    fd: int
    rows: int
    dim: int
    weight_bytes: int
    scale_bytes: int
    scale_offset: int
    total_bytes: int


def open_table(published: str, layer: int) -> ServiceTable:
    """Open layer ``layer``'s table from the service's published file, checking the service lives and the memfd is
    sealed and whole.  Raises when anything is off: a server never falls back to a private copy silently."""
    record = json.loads(Path(published).read_text())
    pid = int(record["pid"])
    if not Path(f"/proc/{pid}").exists():
        raise RuntimeError(f"engram service pid {pid} ({published}) is not running")
    entry = record["layers"].get(str(layer))
    if entry is None:
        raise RuntimeError(f"engram service {published} does not hold layer {layer}")
    path = f"/proc/{pid}/fd/{entry['fd']}"
    fd = os.open(path, os.O_RDONLY | os.O_CLOEXEC)
    total = int(entry["total_bytes"])
    seals = fcntl.fcntl(fd, F_GET_SEALS)
    if os.fstat(fd).st_size != total or seals & SEALS != SEALS:
        os.close(fd)
        raise RuntimeError(f"engram service layer {layer}: memfd {path} is not the sealed {total}-byte table")
    source = entry["source"]
    if _identity(Path(source["weight"][0])) != source["identity"]:
        os.close(fd)
        raise RuntimeError(f"engram service layer {layer}: the raw checkpoint changed since the service started")
    return ServiceTable(
        path, fd, int(entry["rows"]), int(entry["dim"]), int(entry["weight_bytes"]), int(entry["scale_bytes"]),
        int(entry["scale_offset"]), total,
    )


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--raw", required=True, help="the raw checkpoint directory (model.safetensors.index.json)")
    parser.add_argument("--out", required=True, help="where to publish {pid, fd per layer}")
    parser.add_argument(
        "--collapse", action="store_true", help="collapse the running service's published tables onto huge pages"
    )
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", stream=sys.stdout)
    if args.collapse:
        collapse_published(args.out)
        return
    serve(Path(args.raw), Path(args.out))


if __name__ == "__main__":
    main()
