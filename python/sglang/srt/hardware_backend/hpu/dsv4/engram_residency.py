"""Keep shared Engram file pages resident for the service lifetime.

Ported from 1Cat-vLLM-Gaudi ``vllm_gaudi/ops/deepseek_v41_residency.py``:
``aligned_region``, ``locked_shared_bytes``, ``LockedMapping``, ``_owner`` (as
``owner_process``) and ``wait_for_engram_residency``.  The ``EngramResidency``
controller and ``EngramDeviceGate`` are **not** ported — they coordinate processes and
HPU DMA contexts, which is deployment orchestration rather than a portable primitive.

**Why this is here now:** it became coherent only once `checkpoint_layout.host_manifest`
was ported, because that is what produces the `file`/`shard_offset`/`shard_bytes` records
these functions map.  Before that the module had nothing to attach to.

The design is one owner per TP shard and layer, mapping the original files **read-only**,
with workers mapping **the same physical pages** — so a per-process `RLIMIT_MEMLOCK` stays
bounded while the table is shared.  Like the original, this module deliberately does not
import torch or initialize an HPU context, so it can run before any device setup.

Four properties are the reason this is not just `mmap` + `mlock`:

* **`mlock` failure is fatal, not advisory.** If the pages cannot be locked, residency is
  not qualified — the mapping is released and it raises, because a "resident" table that
  can still be reclaimed would silently lose the guarantee.
* **`mincore` verifies residency before readiness is announced.** Locking proves intent;
  `resident_pages` proves the pages are actually in memory.
* **`locked_shared_bytes` credits nothing for ordinary page-cache residency**, because
  that is reclaimable. It counts an inode range **once** even when several processes lock
  it, requires `VmFlags` to show `lo` *and* full RSS, and charges `Locked:` proportionally
  for shared mappings. **Missing evidence gives no credit** — an owner exiting mid-read is
  simply not counted.
* **`PR_SET_PDEATHSIG` plus the parent-pid check** means the mappings go away if the
  controlling process dies, rather than leaking locked pages for the life of the box.
"""

from __future__ import annotations

import contextlib
import ctypes
import json
import os
import re
import resource
import signal
import time
from pathlib import Path

_PAGE_SCAN_CHUNK = 65536


def aligned_region(region):
    """Page-aligned ``(offset, length)`` covering a file region."""
    page = os.sysconf("SC_PAGESIZE")
    offset, length = region["offset"], region["length"]
    if offset < 0 or length <= 0:
        raise ValueError("Invalid Engram mapping extent")
    delta = offset % page
    return offset - delta, ((length + delta + page - 1) // page) * page


def locked_shared_bytes(owners, proc=Path("/proc")):
    """Credit only identical file extents already fully locked by live owners.

    Ordinary page-cache residency is reclaimable and receives no credit.  Each inode range
    is counted once even when several processes lock the same pages.  Our new owners still
    take their own locks and verify `mincore` before readiness.
    """
    wanted: dict = {}
    covered: dict = {}
    for owner in owners:
        for region in owner["regions"]:
            stat = Path(region["file"]).stat()
            key = os.major(stat.st_dev), os.minor(stat.st_dev), stat.st_ino
            offset, size = aligned_region(region)
            wanted.setdefault(key, []).append((offset, offset + size))
    header = re.compile(
        r"^([0-9a-f]+)-([0-9a-f]+) (\S+) ([0-9a-f]+) ([0-9a-f]+):([0-9a-f]+) (\d+)(?: |$)"
    )
    for process in proc.iterdir():
        if not process.name.isdigit():
            continue
        try:
            # Residency helpers use spawn and small address spaces.  Workers' unlocked
            # mappings cannot establish this credit.
            if b"multiprocessing.spawn" not in (process / "cmdline").read_bytes():
                continue
            current, resident, locked = None, 0, 0
            for line in (process / "smaps").read_text().splitlines():
                match = header.match(line)
                if match:
                    start, end, perms, offset, major, minor, inode = match.groups()
                    key = int(major, 16), int(minor, 16), int(inode)
                    current = (
                        (key, int(offset, 16), int(end, 16) - int(start, 16))
                        if (key in wanted and perms.endswith("s"))
                        else None
                    )
                    resident = locked = 0
                elif current is not None and line.startswith("Rss:"):
                    resident = int(line.split()[1]) * 1024
                elif current is not None and line.startswith("Locked:"):
                    locked = int(line.split()[1]) * 1024
                elif current is not None and line.startswith("VmFlags:"):
                    key, offset, size = current
                    # Locked is proportionally charged for shared mappings; VmFlags lo
                    # plus full RSS proves this entire VMA is locked.
                    if "lo" in line.split()[1:] and resident >= size and locked > 0:
                        for start, end in wanted[key]:
                            lo, hi = max(start, offset), min(end, offset + size)
                            if lo < hi:
                                covered.setdefault(key, []).append((lo, hi))
                    current = None
        except (OSError, ValueError):
            # An owner may exit during inspection; missing evidence gives no credit.
            continue
    total = 0
    for intervals in covered.values():
        end = -1
        for lo, hi in sorted(intervals):
            total += max(0, hi - max(lo, end))
            end = max(end, hi)
    return total


class LockedMapping:
    """One read-only, page-locked mapping of a file region."""

    def __init__(self, region):
        self.address = None
        self.lib = ctypes.CDLL(None, use_errno=True)
        self.lib.mmap.restype = ctypes.c_void_p
        self.lib.mmap.argtypes = [
            ctypes.c_void_p,
            ctypes.c_size_t,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_long,
        ]
        for name in ("mlock", "munmap"):
            getattr(self.lib, name).argtypes = [ctypes.c_void_p, ctypes.c_size_t]
            getattr(self.lib, name).restype = ctypes.c_int
        self.lib.mincore.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_void_p]
        self.lib.mincore.restype = ctypes.c_int
        offset, self.length = aligned_region(region)
        fd = os.open(region["file"], os.O_RDONLY)
        try:
            stat = os.fstat(fd)
            if region["offset"] + region["length"] > stat.st_size:
                raise ValueError("Engram mapping exceeds the frozen file")
            self.identity = dict(
                device=stat.st_dev,
                inode=stat.st_ino,
                size=stat.st_size,
                mtime_ns=stat.st_mtime_ns,
            )
            address = self.lib.mmap(None, self.length, 1, 1, fd, offset)  # PROT_READ, MAP_SHARED
        finally:
            os.close(fd)
        if address == ctypes.c_void_p(-1).value:
            raise OSError(ctypes.get_errno(), "Engram read-only mmap failed")
        self.address = address
        if self.lib.mlock(address, self.length):
            error = ctypes.get_errno()
            self.close()
            raise OSError(error, "Engram mlock failed; residency is not qualified")

    def resident_pages(self) -> int:
        page = os.sysconf("SC_PAGESIZE")
        resident = 0
        for start in range(0, self.length, page * _PAGE_SCAN_CHUNK):
            length = min(self.length - start, page * _PAGE_SCAN_CHUNK)
            status = (ctypes.c_ubyte * (length // page))()
            if self.lib.mincore(self.address + start, length, status):
                raise OSError(ctypes.get_errno(), "Engram mincore failed")
            resident += sum(value & 1 for value in status)
        return resident

    def close(self) -> None:
        if self.address is not None:
            self.lib.munmap(self.address, self.length)
            self.address = None


def owner_process(connection, owner, parent_pid) -> None:
    """Lock one owner's regions and report readiness, or report failure."""
    mappings = []
    try:
        # Release only our mappings if the API owner exits without Python cleanup.
        lib = ctypes.CDLL(None, use_errno=True)
        if lib.prctl(1, signal.SIGTERM, 0, 0, 0) or os.getppid() != parent_pid:  # PR_SET_PDEATHSIG
            raise RuntimeError("Engram residency parent disappeared")
        requested = sum(aligned_region(r)[1] for r in owner["regions"])
        soft, hard = resource.getrlimit(resource.RLIMIT_MEMLOCK)
        if hard != resource.RLIM_INFINITY and requested > hard:
            raise RuntimeError(
                f"Engram owner needs {requested} locked bytes; hard limit is {hard}"
            )
        if soft != resource.RLIM_INFINITY and requested > soft:
            resource.setrlimit(resource.RLIMIT_MEMLOCK, (requested, hard))
        for region in owner["regions"]:
            mappings.append(LockedMapping(region))
        page = os.sysconf("SC_PAGESIZE")
        resident = sum(mapping.resident_pages() for mapping in mappings)
        if resident * page != requested:
            raise RuntimeError("Locked Engram mappings are not fully resident")
        connection.send(
            dict(
                ready=True,
                pid=os.getpid(),
                tp=owner["tp"],
                layer=owner["layer"],
                locked_bytes=requested,
                resident_pages=resident,
                files=[mapping.identity for mapping in mappings],
            )
        )
        # EOF also releases the mappings when the controller vanishes.
        connection.recv()
    except EOFError:
        pass
    except BaseException as error:
        with contextlib.suppress(BrokenPipeError, EOFError):
            connection.send(dict(ready=False, error=repr(error)))
    finally:
        for mapping in mappings:
            mapping.close()
        connection.close()


def wait_for_engram_residency(rank: int, world_size: int, *, timeout: int = 900) -> None:
    """Announce initialized device/collectives before pinning the host table."""
    directory = os.environ.get("SGLANG_HPU_DSV41_ENGRAM_DEVICE_GATE")
    if directory is None:
        return
    directory = Path(directory)
    contract = json.loads((directory / "contract.json").read_text())
    if world_size != contract["world_size"] or not 0 <= rank < world_size:
        raise RuntimeError("Engram device/residency world mismatch")
    marker = directory / f"rank{rank}.json"
    with marker.open("x") as stream:
        json.dump(dict(rank=rank, pid=os.getpid()), stream)
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if (directory / "error.json").exists():
            raise RuntimeError(json.loads((directory / "error.json").read_text())["error"])
        if (directory / "ready.json").exists():
            return
        try:
            os.kill(contract["parent_pid"], 0)
        except ProcessLookupError as error:
            raise RuntimeError("Engram residency controller disappeared") from error
        time.sleep(0.05)
    raise TimeoutError("Device initialized but Engram residency is not ready")
