"""Can a torch.compile (hpu_backend) step wait for the host inside itself?

The step publishes ids into a fixed device tensor (``mailbox.copy_``), runs a GEMM chain, and polls ``flag`` with the
probe kernel. A host thread reads the mailbox with raw Synapse DMAs on a stream of its own, and answers by writing
``flag`` the same way: a torch copy into ``flag`` would be ordered after the running step. It answers two questions:

1. Does the publish land in HBM when its node runs, or only when the graph ends (functionalization's copy-back)?
2. Does the poll, traced into the compiled step, wait for and see the host's DMA?

usage: GC_KERNEL_PATH=<probe build>/libdsv41_host_poll_probe.so python torch_probe.py <op .so> [STEPS] [MODE]
"""

import ctypes
import os
import sys
import threading
import time

import torch
import habana_frameworks.torch  # noqa: F401  (registers the HPU device)

torch.ops.load_library(sys.argv[1])
STEPS = int(sys.argv[2]) if len(sys.argv) > 2 else 20
MODE = int(sys.argv[3]) if len(sys.argv) > 3 else 2  # the poll kernel's load mode
HOST_TO_DRAM, DRAM_TO_HOST = 0, 1
CAP = 2_000_000  # ~1.2 s of l0cs loads: an unanswered step ends, it does not hang

syn = ctypes.CDLL("libSynapse.so")
DEVICE = 0  # the process's only acquired device


def check(name, status):
    if status != 0:
        raise RuntimeError(f"{name} failed with synStatus {status}")




def dma(source, size, destination, direction):
    check("synMemCopyAsync", syn.synMemCopyAsync(stream, ctypes.c_uint64(source), ctypes.c_uint64(size),
                                                 ctypes.c_uint64(destination), direction))
    check("synStreamSynchronize", syn.synStreamSynchronize(stream))


device = torch.device("hpu")
mailbox = torch.zeros(64, dtype=torch.int32, device=device)
flag = torch.zeros(64, dtype=torch.int32, device=device)
params = torch.zeros(64, dtype=torch.int32, device=device)
seed = torch.zeros(64, dtype=torch.int32, device=device)
a = torch.randn(8192, 8192, dtype=torch.bfloat16, device=device)
b = torch.randn(8192, 8192, dtype=torch.bfloat16, device=device)

# PyTorch acquires the device on first use; the probe's own stream comes after.
stream = ctypes.c_uint64()
check("synStreamCreateGeneric", syn.synStreamCreateGeneric(ctypes.byref(stream), DEVICE, 0))
# The probe's copies share the device's three H2D/D2H hardware queues with PyTorch's; AFFINITY pins them to some.
affinity = ctypes.c_uint64()
check("synStreamGetAffinity", syn.synStreamGetAffinity(DEVICE, stream, ctypes.byref(affinity)))
mask_range = ctypes.c_uint64()
check("synDeviceGetAffinityMaskRange", syn.synDeviceGetAffinityMaskRange(DEVICE, ctypes.byref(mask_range)))
if os.environ.get("AFFINITY"):
    check("synStreamSetAffinity", syn.synStreamSetAffinity(DEVICE, stream, ctypes.c_uint64(int(os.environ["AFFINITY"], 0))))
pinned = ctypes.c_uint64()
check("synStreamGetAffinity", syn.synStreamGetAffinity(DEVICE, stream, ctypes.byref(pinned)))
print(f"stream affinity: assigned {affinity.value:#x}, now {pinned.value:#x}, device mask range {mask_range.value:#x}")
host = ctypes.c_void_p()
check("synHostMalloc", syn.synHostMalloc(DEVICE, ctypes.c_uint64(4096), 0, ctypes.byref(host)))
words = (ctypes.c_int32 * 1024).from_address(host.value)

# data_ptr() is the pool's handle; a DMA to it page-faults the card. The fixed address is the real one.
mailbox_address = torch.ops.custom_op.dsv41_fixed_address(mailbox)
flag_address = torch.ops.custom_op.dsv41_fixed_address(flag)
mailbox.copy_(torch.arange(64, dtype=torch.int32))
torch.hpu.synchronize()
dma(mailbox_address, 256, host.value, DRAM_TO_HOST)
assert list(words[:4]) == [0, 1, 2, 3], f"the fixed address is not the DMA address: read {list(words[:4])}"
print(f"fixed addresses: mailbox {mailbox_address:#x}, flag {flag_address:#x}")


def step(seed, a, b, mailbox, flag, params):
    mailbox.copy_(seed * 2)
    h = a @ b
    h = h @ b
    polled = torch.ops.custom_op.custom_deepseek_v41_host_poll_i32_gaudi2(flag, params)
    return h[0, :8].float().sum(), polled


compiled = torch.compile(step, backend="hpu_backend")


def answer(sequence, report):
    """The host side: wait for the published ids, then write the flag."""
    start = time.perf_counter()
    while True:
        dma(mailbox_address, 256, host.value, DRAM_TO_HOST)
        if words[0] == 2 * sequence:
            break
        if time.perf_counter() - start > 5:
            report["seen"] = None
            return
    report["seen"] = time.perf_counter()
    words[512] = sequence
    dma(host.value + 2048, 4, flag_address, HOST_TO_DRAM)
    report["answered"] = time.perf_counter()


rows = []
for sequence in range(1, STEPS + 1):
    seed.fill_(sequence)
    params.copy_(torch.tensor([sequence, MODE, CAP] + [0] * 61, dtype=torch.int32))
    torch.hpu.synchronize()
    report = {}
    server = threading.Thread(target=answer, args=(sequence, report))
    launched = time.perf_counter()
    server.start()
    total, polled = compiled(seed, a, b, mailbox, flag, params)
    polled = polled.cpu()
    done = time.perf_counter()
    server.join()
    seen = report.get("seen")
    answered = report.get("answered")
    dma(flag_address, 4, host.value + 1024, DRAM_TO_HOST)
    rows.append((sequence, None if seen is None else (seen - launched) * 1e3,
                 None if answered is None else (answered - launched) * 1e3, (done - launched) * 1e3,
                 int(polled[0]), int(polled[1]), int(polled[2]), words[256]))

print("step  ids seen (ms)  flag DMA done (ms)  step done (ms)  poll iterations  poll saw  reached  flag after")
for sequence, seen, answered, done, iterations, value, reached, after in rows:
    seen_text = "never" if seen is None else f"{seen:8.3f}"
    answered_text = "never" if answered is None else f"{answered:8.3f}"
    print(f"{sequence:4d}  {seen_text:>13}  {answered_text:>18}  {done:14.3f}  {iterations:15d}  {value:8d}  "
          f"{reached:7d}  {after:10d}")
