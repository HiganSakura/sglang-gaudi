"""Time AOT recipes on one card and compare their outputs on the same inputs.

Binds every launch tensor of each recipe by name: tensors read by several recipes are shared (random normal, a
--fill constant, or a --load'ed torch.save file), each recipe's outputs get their own buffers. A recipe is pushed
--iters times into one AotProgram and launched once; the time is the wall time of that launch over --iters.

  python devtools/hpu/minimax_h3_recipe_bench.py A.recipe B.recipe --fill live=32600 --output out [--iters 10]

Run on one card with GC_KERNEL_PATH naming the kernel library the recipes were compiled with.
"""

from __future__ import annotations

import argparse
import glob
import os
import time

import numpy as np
import torch

from sglang.srt.hardware_backend.hpu.aot_model import _SYN_DTYPES, _address, _compute_stream


def _tensor(dtype: torch.dtype, shape: list, fill: float | None, generator: torch.Generator) -> torch.Tensor:
    if fill is not None:
        return torch.full(shape, fill, dtype=dtype if dtype != torch.float8_e4m3fn else torch.float32).to(dtype)
    if dtype in (torch.int32, torch.int64, torch.int8):
        return torch.zeros(shape, dtype=dtype)
    return torch.randn(shape, generator=generator).to(dtype)


def _sram_addresses(sizes: dict, names: list) -> dict:
    """The serving driver's SRAM layout (minimax_h3_aot.sram_layout) for `names`."""
    from sglang.multimodal_gen.runtime.models.dits.minimax_h3_aot import sram_layout

    placed = sram_layout({name: sizes[name] for name in names})
    print(f"SRAM: {', '.join(f'{n} at {a:#x}' for n, a in placed.items())}")
    return placed


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("recipes", nargs="+")
    parser.add_argument("--iters", type=int, default=10)
    parser.add_argument("--repeat", type=int, default=3, help="timed launches; the minimum is reported")
    parser.add_argument("--fill", action="append", default=[], help="name=value: bind a constant")
    parser.add_argument("--load", action="append", default=[], help="name=path: bind a torch.save'd tensor")
    parser.add_argument("--output", help="output tensor compared against the first recipe's")
    parser.add_argument("--save", help="torch.save the --output of every recipe to this path")
    parser.add_argument("--sram", default="", help="name,...: bind these tensors (and their name#n written copies) "
                        "in the card's SRAM instead of HBM (needs csrc/hpu/sram_launch's "
                        "shim preloaded; the recipe must not use SRAM itself)")
    args = parser.parse_args()

    from sglang.srt.hardware_backend.hpu._native_moe import AotProgram, AotRecipe

    import habana_frameworks.torch  # noqa: F401

    fills = {k: float(v) for k, v in (f.split("=", 1) for f in args.fill)}
    loads = {k: torch.load(v) for k, v in (f.split("=", 1) for f in args.load)}
    generator = torch.Generator().manual_seed(0)
    # hpu_fixed_address (csrc/hpu/runtime), as the serving driver loads it.
    torch.ops.load_library(glob.glob(os.path.join(os.environ["SGLANG_DIFFUSION_HPU_NATIVE_DIR"], "hpu_runtime_pt2*.so"))[0])
    stream = _compute_stream()
    shared: dict = {}
    outputs: list = []
    for path in args.recipes:
        recipe = AotRecipe.load(path)
        workspace = torch.empty(max(recipe.workspace_size(), 1), dtype=torch.uint8, device="hpu")
        own: dict = {}
        sram_names = [n for n in args.sram.split(",") if n]
        aliases: dict = {}
        sram_bytes: dict = {}
        for name, syn_dtype, sizes, is_input in recipe.tensors():
            dtype, shape = _SYN_DTYPES[syn_dtype], list(reversed(sizes))
            if "#" in name and name.split("#")[0] in sram_names:
                aliases[name] = name.split("#")[0]
                sram_bytes[aliases[name]] = int(np.prod(shape)) * torch.empty((), dtype=dtype).element_size()
                continue
            if is_input:
                if name not in shared:
                    host = loads[name] if name in loads else _tensor(dtype, shape, fills.get(name), generator)
                    shared[name] = host.to(dtype).reshape(shape).to("hpu")
                tensor = shared[name]
                if tensor.dtype != dtype or list(tensor.shape) != shape:
                    raise RuntimeError(f"{path}: {name} is {dtype} {shape} here, {tensor.dtype} {list(tensor.shape)} before")
                own[name] = tensor
            else:
                own[name] = torch.zeros(shape, dtype=dtype, device="hpu")
        torch.hpu.synchronize()
        addresses = {name: _address(t) for name, t in own.items()}
        sram_bytes.update({n: t.numel() * t.element_size() for n, t in own.items() if n in sram_names})
        placed = _sram_addresses(sram_bytes, [n for n in sram_names if n in sram_bytes])
        addresses.update(placed)
        addresses.update({name: placed[base] for name, base in aliases.items()})
        program = AotProgram()
        for _ in range(args.iters):
            program.push(recipe, addresses)
        torch.hpu.synchronize()
        program.launch(stream, _address(workspace))
        torch.hpu.synchronize()
        best = float("inf")
        for _ in range(args.repeat):
            start = time.perf_counter()
            program.launch(stream, _address(workspace))
            torch.hpu.synchronize()
            best = min(best, (time.perf_counter() - start) / args.iters)
        line = f"{path}: {best * 1e3:.4f} ms a launch (workspace {recipe.workspace_size() >> 20} MB)"
        if args.output:
            out = own[args.output].float().cpu()
            outputs.append(out)
            if len(outputs) > 1:
                ref = outputs[0]
                cos = torch.nn.functional.cosine_similarity(out.flatten(), ref.flatten(), dim=0).item()
                err = (out - ref).abs()
                rel = (err.norm() / ref.norm()).item()
                line += f"; vs first: cosine {cos:.6f}, rel L2 {rel:.2e}, max abs {err.max().item():.3e}"
        print(line, flush=True)
        del workspace
    if args.save:
        torch.save(outputs, args.save)


if __name__ == "__main__":
    main()
