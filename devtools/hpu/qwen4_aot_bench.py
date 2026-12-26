"""Device time of AOT recipes on random inputs, no model: `qwen4_aot_bench.py DIR KIND:A:B ...` (index inputs zero,
`iota` 0..n, `seq_len` = A). Run with the serve env (probe_env.sh)."""
import glob, json, os, sys, time
import torch, habana_frameworks.torch  # noqa
torch.ops.load_library(glob.glob(os.environ["SGLANG_HPU_QWEN38_NATIVE_DIR"] + "/flashinfer_gaudi_ops*.so")[0])
torch.ops.load_library(glob.glob(os.environ["SGLANG_HPU_QWEN38_NATIVE_DIR"] + "/hpu_runtime_pt2*.so")[0])
from sglang.srt.hardware_backend.hpu._native_moe import AotProgram, AotRecipe
from sglang.srt.hardware_backend.hpu.aot_model import _SYN_DTYPES, _address, _compute_stream

directory = sys.argv[1]
manifest = json.load(open(os.path.join(directory, "manifest.json")))
files = {(e["kind"], *e["sizes"]): e["file"] for e in manifest["recipes"]}
stream = _compute_stream()
shared = {}
for spec in sys.argv[2:]:
    kind, a, b = spec.split(":")
    recipe = AotRecipe.load(os.path.join(directory, files[(kind, int(a), int(b))]))
    buffers = {}
    for name, syn, sizes, _ in recipe.tensors():
        dtype, shape = _SYN_DTYPES[syn], list(reversed(sizes))
        key = (name, dtype, tuple(shape))
        if key in shared and not os.environ.get("AOT_REAL"):
            buffers[name] = shared[key]
            continue
        if dtype in (torch.int32, torch.int64):
            t = torch.zeros(shape, dtype=dtype, device="hpu")
            if name == "iota":
                t = torch.arange(shape[0], dtype=dtype, device="hpu")
            if name == "slots":
                rows_, width_ = shape
                groups_ = torch.randint(0, 393280 // 4 - 1, (rows_, (width_ - 3) // 4, 1)) * 4
                tok_ = (groups_ + torch.arange(4)).reshape(rows_, -1)
                tail_ = torch.randint(0, 393280, (rows_, 3))
                t = torch.cat([tok_, tail_], 1).to(dtype).to("hpu")
            if name in ("seq_len", "total_len"):
                t.fill_(int(a))
            if os.environ.get("AOT_REAL") and kind == "prefill_qsa":
                ctx = int(os.environ.get("AOT_CTX", b))  # the request length with this chunk
                if name == "total_len":
                    t.fill_(ctx)
                if name == "prefix_len":
                    t.fill_(ctx - int(a))
                if name == "positions":
                    t.copy_(torch.arange(ctx - int(a), ctx, dtype=dtype, device="hpu").expand(shape[0], -1))
                if name == "key_table":
                    t.copy_(torch.arange(shape[0], dtype=dtype, device="hpu") + 64)

        elif dtype == torch.float8_e4m3fn:
            t = (torch.randn(shape, device="hpu") * 0.5).to(dtype)
        else:
            t = (torch.randn(shape, device="hpu") * 0.05).to(dtype)
        shared[key] = buffers[name] = t
    workspace = torch.empty(max(recipe.workspace_size(), 1), dtype=torch.uint8, device="hpu")
    torch.hpu.synchronize()
    addresses = {n: _address(t) for n, t in buffers.items()}
    addresses_ws = _address(workspace)
    program = AotProgram()
    for _ in range(int(os.environ.get("AOT_REPEAT", "1"))):
        program.push(recipe, addresses)
    for _ in range(3):
        program.launch(stream, addresses_ws)
    torch.hpu.synchronize()
    t = time.perf_counter()
    n = 20
    for _ in range(n):
        program.launch(stream, addresses_ws)
    torch.hpu.synchronize()
    print(f"{spec}: {(time.perf_counter() - t) / n * 1e3:.3f} ms", flush=True)
    trace = os.environ.get("AOT_TRACE")
    if trace:
        activities = [torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.HPU]
        with torch.profiler.profile(activities=activities) as profiler:
            for _ in range(3):
                program.launch(stream, addresses_ws)
                torch.hpu.synchronize()
        os.makedirs(trace, exist_ok=True)
        profiler.export_chrome_trace(os.path.join(trace, spec.replace(":", "-") + ".trace.json"))
