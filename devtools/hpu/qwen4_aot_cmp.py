"""Run one recipe kind from two AOT dirs on identical inputs and compare every buffer afterwards:
`qwen4_aot_cmp.py DIR_A DIR_B KIND:A:B` (realistic QSA positions for a request of AOT_CTX tokens, as qwen4_aot_bench AOT_REAL)."""
import glob, json, os, sys
import torch, habana_frameworks.torch  # noqa
torch.ops.load_library(glob.glob(os.environ["SGLANG_HPU_QWEN38_NATIVE_DIR"] + "/flashinfer_gaudi_ops*.so")[0])
torch.ops.load_library(glob.glob(os.environ["SGLANG_HPU_QWEN38_NATIVE_DIR"] + "/hpu_runtime_pt2*.so")[0])
from sglang.srt.hardware_backend.hpu._native_moe import AotProgram, AotRecipe
from sglang.srt.hardware_backend.hpu.aot_model import _SYN_DTYPES, _address, _compute_stream

dir_a, dir_b, spec = sys.argv[1:4]
kind, a, b = spec.split(":"); a, b = int(a), int(b)
ctx = int(os.environ.get("AOT_CTX", b))
stream = _compute_stream()
recipes = []
for d in (dir_a, dir_b):
    m = json.load(open(os.path.join(d, "manifest.json")))
    f = {(e["kind"], *e["sizes"]): e["file"] for e in m["recipes"]}[(kind, a, b)]
    recipes.append(AotRecipe.load(os.path.join(d, f)))
torch.manual_seed(0)
buffers = {}
for name, syn, sizes, _ in recipes[0].tensors():
    dtype, shape = _SYN_DTYPES[syn], list(reversed(sizes))
    if dtype in (torch.int32, torch.int64):
        t = torch.zeros(shape, dtype=dtype, device="hpu")
        if name == "iota":
            t = torch.arange(shape[0], dtype=dtype, device="hpu")
        if name == "seq_len":
            t.fill_(a)
        if name == "total_len":
            t.fill_(ctx)
        if name == "prefix_len":
            t.fill_(ctx - a)
        if name == "positions":
            t.copy_(torch.arange(ctx - a, ctx, dtype=dtype, device="hpu").expand(shape[0], -1))
        if name == "key_table":
            t.copy_(torch.arange(shape[0], dtype=dtype, device="hpu") + 64)
        if name == "out_cache_loc":
            t.copy_(torch.arange(ctx - a, ctx, dtype=dtype, device="hpu") + 64)
    elif dtype == torch.float8_e4m3fn:
        t = (torch.randn(shape, device="hpu") * 0.5).to(dtype)
    elif name in ("k_cache", "v_cache"):
        # FP8 KV held as BF16 pairs: valid E4M3 bytes, not random BF16 bits (NaN encodings).
        t = (torch.randn(shape[:-1] + [shape[-1] * 2], device="hpu") * 0.5).to(torch.float8_e4m3fn).view(torch.bfloat16)
    else:
        t = (torch.randn(shape, device="hpu") * 0.05).to(dtype)
    buffers[name] = t
names_b = {n for n, *_ in recipes[1].tensors()}
assert names_b == set(buffers), (names_b ^ set(buffers))
initial = {n: t.clone() for n, t in buffers.items()}
results = []
for r in recipes:
    for n, t in buffers.items():
        t.copy_(initial[n])
    ws = torch.empty(max(r.workspace_size(), 1), dtype=torch.uint8, device="hpu")
    torch.hpu.synchronize()
    p = AotProgram(); p.push(r, {n: _address(t) for n, t in buffers.items()})
    p.launch(stream, _address(ws)); torch.hpu.synchronize()
    results.append({n: t.clone() for n, t in buffers.items() if not torch.equal(t.view(torch.uint8) if t.dtype == torch.float8_e4m3fn else t, initial[n].view(torch.uint8) if t.dtype == torch.float8_e4m3fn else initial[n])})
print("written by A:", sorted(results[0]), " by B:", sorted(results[1]))
for n in sorted(set(results[0]) | set(results[1])):
    x, y = results[0].get(n, initial[n]), results[1].get(n, initial[n])
    if x.dtype == torch.float8_e4m3fn:
        x, y = x.view(torch.uint8), y.view(torch.uint8)
    same = torch.equal(x, y)
    print(f"  {n}: nan A {torch.isnan(x.float()).sum().item()} B {torch.isnan(y.float()).sum().item()}")
    diff = (x.float() - y.float()).abs().max().item()
    print(f"{n}: identical {same}, max |diff| {diff:.3g}, max |x| {x.float().abs().max().item():.3g}")
