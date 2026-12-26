"""Check the card-free AOT MiniMax-H3 DiT block (rust/sglang-hpu-moe ``h3_aot``) against the PyTorch block.

Loads one real block from the checkpoint, runs the PyTorch block (``MiniMaxH3DiTBlock.forward``'s eager path, built
from the model module's own helpers) eagerly on the card in BF16 and in online FP8, optionally in FP32 on the CPU,
then launches the recipe for the same inputs and reports cosine / max error and milliseconds a block.

  devtools/hpu/minimax_h3_aot_block_check.py --recipes /data/minimax-h3/aot --rows 4096 --live 4059 --cpu

Run on one card with GC_KERNEL_PATH naming the kernel library the recipes were compiled with
(devtools/hpu/minimax_h3_aot.sh).
"""

from __future__ import annotations

import argparse
import glob
import json
import math
import os
import time

import torch
import torch.nn.functional as F
from safetensors import safe_open

from sglang.multimodal_gen.runtime.models.dits.minimax_h3 import (
    _apply_rope,
    _modulate_gate,
    _modulate_scale_shift,
    _reorder_grouped_qkv_to_qkv,
    _rope_cos_sin_cache,
    _silu_mul,
)

_BF16 = torch.bfloat16
_MODALITIES = 3


def _load_block(transformer: str, layer: int, config: dict) -> dict:
    """``blocks.<layer>.*`` on the CPU, the fused QKV rows in the model's [q | k | v] order, plus ``rope.inv_freq``."""
    with open(os.path.join(transformer, "model.safetensors.index.json")) as f:
        weight_map = json.load(f)["weight_map"]
    prefix = f"blocks.{layer}."
    names = [n for n in weight_map if n.startswith((prefix, "time_embedder."))] + ["rope.inv_freq"]
    tensors = {}
    for file in sorted({weight_map[n] for n in names}):
        with safe_open(os.path.join(transformer, file), "pt") as f:
            for name in names:
                if weight_map[name] == file:
                    tensors[name.removeprefix(prefix)] = f.get_tensor(name)
    tensors["attn.qkv_proj.weight"] = _reorder_grouped_qkv_to_qkv(
        tensors["attn.qkv_proj.weight"],
        num_query_groups=config["num_attention_heads"],
        heads_per_group=1,
        head_dim=config["attention_head_dim"],
    )
    return tensors


def _time_embedding(weights: dict, timesteps: torch.Tensor, frequencies: int) -> torch.Tensor:
    """``MiniMaxH3TimeEmbedder.forward`` in FP32, then ``silu(t_emb).to(bf16)`` as the model's forward feeds AdaLN."""
    half = frequencies // 2
    freqs = torch.exp(-math.log(10000.0) * torch.arange(half, dtype=torch.float32) / half)
    args = timesteps.float()[:, None] * freqs[None]
    hidden = torch.cat([torch.cos(args), torch.sin(args)], dim=-1)
    hidden = F.linear(hidden, weights["time_embedder.proj_in.weight"].float(), weights["time_embedder.proj_in.bias"].float())
    hidden = F.linear(F.silu(hidden), weights["time_embedder.proj_out.weight"].float(), weights["time_embedder.proj_out.bias"].float())
    return F.silu(hidden).to(_BF16)


def _inputs(config: dict, weights: dict, rows: int, live: int, embeddings: int, seed: int) -> dict:
    """A packed sequence like an fl2va step: text, audio, then video rows on a (t, h, w) grid, the first frames
    conditioning ones at their own timestep; the step's two timestep embeddings, the bucket's rest zero."""
    inv_freq = weights.pop("rope.inv_freq")
    generator = torch.Generator().manual_seed(seed)
    hidden = config["hidden_size"]
    text, audio = min(512, live // 8), min(256, live // 8)
    tags = torch.zeros(rows, dtype=torch.long)
    tags[:text], tags[text : text + audio] = 1, 2
    # Every row at the video timestep (index 1) but the conditioning frames' (index 0).
    inverse = torch.ones(rows, dtype=torch.long)
    inverse[text + audio : text + audio + (live - text - audio) // 8] = 0
    positions = torch.zeros(rows, 3)
    positions[:text, 0] = torch.arange(text)
    frame = torch.arange(live - text - audio)
    width, height = 42, 24
    positions[text + audio : live, 0] = text + frame // (width * height)
    positions[text + audio : live, 1] = (frame // width) % height
    positions[text + audio : live, 2] = frame % width
    per_axis = positions.unsqueeze(-1) * inv_freq.float().view(1, 1, -1)
    freqs = torch.cat(per_axis.unbind(dim=1), dim=-1)
    # Sigmas: the conditioning rows' noise augmentation and a mid-schedule video step, sorted as torch.unique does.
    timesteps = torch.tensor([0.05, 0.7])
    adaln_input = torch.zeros(embeddings, config["time_embed_dim"], dtype=_BF16)
    adaln_input[: len(timesteps)] = _time_embedding(weights, timesteps, config["timestep_input_dim"])
    for name in [n for n in weights if n.startswith("time_embedder.")]:
        del weights[name]
    return {
        "hidden_in": torch.randn(rows, hidden, generator=generator).to(_BF16),
        "adaln_input": adaln_input,
        "combined_indices": inverse * _MODALITIES + tags,
        "rope_cache": _rope_cos_sin_cache(torch.cat((freqs, freqs), dim=-1), dtype=_BF16),
        "live": live,
    }


def _quantize_rows(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    from sglang.srt.hardware_backend.hpu.linear_fp8_online import _quantize_rows as quantize

    return quantize(x)


def _fp8_weights(weights: dict) -> dict:
    """The online FP8 form of every linear weight (``HPUOnlineFp8LinearMethod``), on the card."""
    out = dict(weights)
    for name in [n for n in weights if n.endswith(".weight") and weights[n].dim() == 2]:
        weight, scale = _quantize_rows(weights[name])
        out[name], out[name + "_scale"] = weight, scale.reshape(1, -1)
    return out


def _reference(weights: dict, inputs: dict, config: dict, *, mode: str) -> torch.Tensor:
    """``MiniMaxH3DiTBlock.forward`` with ``adaln_params=None`` on a non-CUDA device; ``mode`` bf16 | fp8 | fp32."""
    dtype = torch.float32 if mode == "fp32" else _BF16
    hidden, inner = config["hidden_size"], config["num_attention_heads"] * config["attention_head_dim"]
    heads, head_dim = config["num_attention_heads"], config["attention_head_dim"]

    def linear(module: str, x: torch.Tensor) -> torch.Tensor:
        bias = weights.get(module + ".bias")
        if mode != "fp8":
            return F.linear(x, weights[module + ".weight"], bias)
        rows, scale = _quantize_rows(x)
        out = torch.ops.hpu.fp8_gemm_v2(
            A=rows, trans_A=False, B=weights[module + ".weight"], trans_B=True, D=None, out_dtype=x.dtype,
            A_scale_inv=scale, B_scale_inv=weights[module + ".weight_scale"], bias=None, accumulate=False,
        )
        return out if bias is None else out + bias

    def norm(name: str, x: torch.Tensor, eps: float) -> torch.Tensor:
        return F.rms_norm(x, (x.shape[-1],), weights[name + ".weight"], eps)

    def attend(q, k, v):
        q, k, v = (t.transpose(0, 1).unsqueeze(0).contiguous() for t in (q, k, v))
        if mode == "fp32":
            out = F.scaled_dot_product_attention(q, k, v, scale=head_dim**-0.5)
        else:
            from habana_frameworks.torch.hpex.kernels import FusedSDPA

            out = FusedSDPA.apply(q, k, v, None, 0.0, False, head_dim**-0.5, "None", True)
        return out[0].transpose(0, 1)

    x, indices, live = inputs["hidden_in"], inputs["combined_indices"], inputs["live"]
    table = linear("adaln_proj.linear", inputs["adaln_input"])
    m = table.shape[0]
    shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = table.view(m * _MODALITIES, 6 * hidden).chunk(6, dim=-1)
    residual = x
    h = _modulate_scale_shift(norm("norm1", x, config["norm_eps"]), shift_msa, scale_msa, indices, dtype=dtype)
    rows = h.shape[0]
    q, k, v = linear("attn.qkv_proj", h).split(inner, dim=-1)
    q, k, v = (t.reshape(rows, heads, head_dim) for t in (q, k, v))
    q = _apply_rope(norm("attn.q_norm", q, config["qk_norm_eps"]), inputs["rope_cache"])
    k = _apply_rope(norm("attn.k_norm", k, config["qk_norm_eps"]), inputs["rope_cache"])
    out = torch.zeros_like(q)
    out[:live] = attend(q[:live], k[:live], v[:live])
    h = linear("attn.out_proj", out.reshape(rows, inner))
    x = _modulate_gate(residual, gate_msa, h, indices, dtype=dtype)
    h = _modulate_scale_shift(norm("norm2", x, config["norm_eps"]), shift_mlp, scale_mlp, indices, dtype=dtype)
    h = linear("mlp.fc2", _silu_mul(linear("mlp.fc1", h), reuse_input=False))
    return _modulate_gate(x, gate_mlp, h, indices, dtype=dtype)


def _compare(name: str, got: torch.Tensor, want: torch.Tensor, live: int) -> None:
    got, want = got[:live].double().cpu(), want[:live].double().cpu()
    cosine = F.cosine_similarity(got.flatten(), want.flatten(), dim=0).item()
    error = (got - want).abs()
    relative = (error.norm() / want.norm()).item()
    print(f"  {name:28s} cosine {cosine:.6f}  max abs {error.max().item():.4g}  rel L2 {relative:.3e}", flush=True)


class _AotBlock:
    """A block recipe launched once per entry of ``launches`` (each its own buffers), one program."""

    def __init__(self, path: str, weights: dict, launches: list[dict]):
        from sglang.srt.hardware_backend.hpu._native_moe import AotProgram, AotRecipe
        from sglang.srt.hardware_backend.hpu.aot_model import _address, _compute_stream

        self.recipe = AotRecipe.load(path)
        self.program = AotProgram()
        for buffers in launches:
            self.program.push(self.recipe, self._addresses(weights, buffers))
        self.workspace = torch.empty(max(self.recipe.workspace_size(), 1), dtype=torch.uint8, device="hpu")
        torch.hpu.synchronize()
        self.workspace_address = _address(self.workspace)
        self.stream = _compute_stream()

    def _addresses(self, weights: dict, buffers: dict) -> dict:
        from sglang.srt.hardware_backend.hpu.aot_model import _SYN_DTYPES, _address

        torch.hpu.synchronize()
        addresses, problems = {}, []
        for name, syn_dtype, sizes, _ in self.recipe.tensors():
            tensor = buffers.get(name)
            if tensor is None and name.startswith("layer."):
                tensor = weights.get(name.removeprefix("layer."))
            shape = list(reversed(sizes))
            if tensor is None or tensor.dtype != _SYN_DTYPES[syn_dtype] or list(tensor.shape) != shape or not tensor.is_contiguous():
                found = None if tensor is None else (tensor.dtype, list(tensor.shape))
                problems.append(f"{name}: recipe {_SYN_DTYPES.get(syn_dtype)} {shape}, bound {found}")
                continue
            addresses[name] = _address(tensor)
        if problems:
            raise RuntimeError("the recipe does not match:\n  " + "\n  ".join(problems))
        return addresses

    def run(self) -> None:
        self.program.launch(self.stream, self.workspace_address)

    def time(self, repeats: int) -> float:
        self.run()
        torch.hpu.synchronize()
        started = time.perf_counter()
        for _ in range(repeats):
            self.run()
        torch.hpu.synchronize()
        return (time.perf_counter() - started) / repeats * 1e3


def _check_chain(recipe, weights, card, buffers, first, config, *, precision, launches, repeats, live) -> None:
    """``launches`` blocks (the same weights) in one program, activations ping-ponged, against the eager blocks."""
    ping = [torch.empty_like(buffers["hidden_out"]) for _ in range(2)]
    plan = [dict(buffers, hidden_in=card["hidden_in"] if i == 0 else ping[(i + 1) % 2], hidden_out=ping[i % 2])
            for i in range(launches)]
    program = _AotBlock(recipe, weights, plan)
    for t in ping:
        t.fill_(float("nan"))
    program.run()
    torch.hpu.synchronize()
    got = ping[(launches - 1) % 2].clone()
    ms = program.time(repeats) / launches
    want = first
    with torch.no_grad():
        for _ in range(launches - 1):
            want = _reference(weights, dict(card, hidden_in=want), config, mode=precision)
    print(f"  {launches} chained launches: {ms:.2f} ms/block", flush=True)
    _compare(f"chain of {launches} vs eager", got, want, live)


def _time_eager(fn, repeats: int) -> float:
    fn()
    torch.hpu.synchronize()
    started = time.perf_counter()
    for _ in range(repeats):
        fn()
    torch.hpu.synchronize()
    return (time.perf_counter() - started) / repeats * 1e3


def _load_address_op(directory: str) -> None:
    """``torch.ops.custom_op.hpu_fixed_address`` (csrc/hpu/runtime) from the native library directory."""
    modules = glob.glob(os.path.join(directory, "hpu_runtime_pt2*.so"))
    if len(modules) != 1:
        raise RuntimeError(f"expected one hpu_runtime_pt2 module in {directory}, found {modules}")
    torch.ops.load_library(modules[0])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", default="/data/MiniMax-H3/FL2VA/transformer")
    parser.add_argument("--recipes", required=True, help="h3_aot output directory")
    parser.add_argument("--rows", type=int, required=True, help="a compiled row bucket")
    parser.add_argument("--live", type=int, help="live rows (default: all)")
    parser.add_argument("--layer", type=int, default=0)
    parser.add_argument("--precisions", default="bf16,fp8")
    parser.add_argument("--cpu", action="store_true", help="also the FP32 CPU block (slow beyond a few K rows)")
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--inputs", help="a block's inputs saved by minimax_h3_aot_tp_check.py --dump-dir (real "
                        "activations; --rows must be their row count)")
    parser.add_argument("--chain", type=int, default=2,
                        help="also run this many launches in one program, each block's output the next one's input")
    parser.add_argument("--native-dir", default=os.environ.get("SGLANG_HPU_QWEN38_NATIVE_DIR", "/data/qwen38/native/lib"),
                        help="the built csrc/hpu libraries (hpu_runtime_pt2: card addresses for the launch)")
    args = parser.parse_args()

    import habana_frameworks.torch  # noqa: F401  (registers the hpu device)

    _load_address_op(args.native_dir)
    with open(os.path.join(args.model, "config.json")) as f:
        config = json.load(f)
    with open(os.path.join(args.recipes, "manifest.json")) as f:
        manifest = json.load(f)
    live = args.live or args.rows
    cpu_weights = _load_block(args.model, args.layer, config)
    inputs = _inputs(config, cpu_weights, args.rows, live, manifest["embeddings"], args.seed)
    if args.inputs:
        saved = torch.load(args.inputs)
        adaln_input = torch.zeros_like(inputs["adaln_input"])
        adaln_input[: saved["adaln_input"].shape[0]] = saved["adaln_input"]
        live = saved["live"]
        inputs = {"hidden_in": saved["hidden_in"], "adaln_input": adaln_input,
                  "combined_indices": saved["combined_indices"].long(), "rope_cache": saved["rope_cache"], "live": live}
    print(f"block {args.layer}: {args.rows} rows, {live} live", flush=True)

    fp32 = None
    if args.cpu:
        started = time.perf_counter()
        fp32 = _reference({n: t.float() for n, t in cpu_weights.items()},
                          {k: (v.float() if isinstance(v, torch.Tensor) and v.is_floating_point() else v) for k, v in inputs.items()},
                          config, mode="fp32")
        print(f"  CPU FP32 reference in {time.perf_counter() - started:.1f} s", flush=True)

    weights = {n: t.to("hpu") for n, t in cpu_weights.items()}
    card = {k: (v.to("hpu") if isinstance(v, torch.Tensor) else v) for k, v in inputs.items()}
    out = torch.empty(args.rows, config["hidden_size"], dtype=_BF16, device="hpu")
    buffers = {
        "hidden_in": card["hidden_in"],
        "adaln_input": card["adaln_input"],
        "combined_indices": card["combined_indices"].to(torch.int32),
        "rope_cache": card["rope_cache"],
        "live_rows": torch.tensor([live], dtype=torch.int32, device="hpu"),
        "hidden_out": out,
    }
    outputs = {}
    for precision in args.precisions.split(","):
        bound = _fp8_weights(weights) if precision == "fp8" else weights
        with torch.no_grad():
            eager = _reference(bound, card, config, mode=precision)
            eager_ms = _time_eager(lambda: _reference(bound, card, config, mode=precision), args.repeats)
        recipe = os.path.join(args.recipes, f"block-{precision}-{args.rows}.recipe")
        block = _AotBlock(recipe, bound, [buffers])
        out.fill_(float("nan"))
        block.run()
        torch.hpu.synchronize()
        got = out.clone()
        aot_ms = block.time(args.repeats)
        outputs[precision] = got
        print(f"{precision}: AOT {aot_ms:.2f} ms/block, eager PyTorch {eager_ms:.2f} ms/block, "
              f"workspace {block.recipe.workspace_size() >> 20} MB", flush=True)
        if not torch.isfinite(got[:live]).all():
            print("  AOT output has non-finite values", flush=True)
        # The residual dominates a block's output: also compare what the block adds to it.
        x = card["hidden_in"]
        _compare(f"AOT vs eager {precision}", got, eager, live)
        _compare(f"  update (out - in)", got - x, eager - x, live)
        if fp32 is not None:
            x32 = inputs["hidden_in"].float()
            _compare(f"AOT {precision} vs CPU FP32", got, fp32, live)
            _compare(f"  update (out - in)", got.cpu().float() - x32, fp32 - x32, live)
            _compare(f"eager {precision} vs CPU FP32", eager, fp32, live)
            _compare(f"  update (out - in)", eager.cpu().float() - x32, fp32 - x32, live)
        if live < args.rows:
            _compare(f"AOT {precision} padding rows", got[live:], eager[live:], args.rows - live)
        del block
        if args.chain > 1:
            _check_chain(recipe, bound, card, buffers, eager, config, precision=precision, launches=args.chain,
                         repeats=args.repeats, live=live)
        del eager
    if "bf16" in outputs and "fp8" in outputs:
        _compare("AOT FP8 vs AOT BF16", outputs["fp8"], outputs["bf16"], live)
        x = card["hidden_in"]
        _compare("  update (out - in)", outputs["fp8"] - x, outputs["bf16"] - x, live)


if __name__ == "__main__":
    main()
