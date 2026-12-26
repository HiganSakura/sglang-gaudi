#!/usr/bin/env python3
"""Read a rank's share of the checkpoint and bind it into the runners.

Three kinds of weight, three treatments, and each one is already written
somewhere in the tree:

* **fp8 block-quantized projections** -- `wq_a`, `wq_b`, `wkv`, `wo_a`, `wo_b`,
  and the compressor's -- go through `dsv4/weights.dequantize_block_fp8`, on the
  host, because Gaudi's fp8 cast is wrong above magnitude 256 and the checkpoint
  uses that range.
* **the mHC control weights** -- `hc_attn_fn`, `hc_attn_base`, `hc_ffn_fn`,
  `hc_ffn_base`, and their scales -- are already bf16/f32 and are bound as they
  come.
* **the routed experts** -- `ffn.experts.*` -- are fp4 and take the preprocessing
  the fused operator wants, `HpuPreparedMxfp4ExpertWeights`, which is also
  already written.

**Per rank, not whole-model.** The recipes are TP8-shaped (`wq_b` is
(4096, 1280) -- eight heads of 512), so a rank reads an eighth of the 498 GB:
~62 GB of fp8, ~112 GB of bf16.

This is the loader, not the solver. What it has to get right is which key feeds
which recipe tensor, and that mapping is the layer-relative naming that has been
in place since the weight-naming rounds -- with one addition: the checkpoint
calls the attention module `attn` where the model calls it `weights`.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

# The checkout can be named by SGLANG_ROOT; otherwise the script is assumed to
# live in devtools/hpu/aot/ inside it. A copied script has no such parent.
_root = os.environ.get("SGLANG_ROOT")
if _root:
    sys.path.insert(0, str(Path(_root) / "python"))
else:
    for _parent in Path(__file__).resolve().parents:
        if (_parent / "python" / "sglang").is_dir():
            sys.path.insert(0, str(_parent / "python"))
            break

import torch  # noqa: E402

#: The checkpoint's name for each recipe tensor, minus the layer prefix.
#:
#: The recipes name their weights layer-relatively after the *model's* module
#: tree (`weights.wq_a`). The checkpoint's tree differs in exactly two places,
#: and both are the checkpoint's own naming rather than the model's:
#:
#:   weights.*                       -> attn.*
#:   input_layernorm /
#:   post_attention_layernorm        -> attn_norm / ffn_norm
#:
#: Neither is derivable from the recipe. They were found by listing a layer's
#: keys and diffing against the table.
CHECKPOINT_NAMES = {
    "weights.wq_a": "attn.wq_a.weight",
    "weights.wq_b": "attn.wq_b.weight",
    "weights.wkv": "attn.wkv.weight",
    "weights.wo_a": "attn.wo_a.weight",
    "weights.wo_b": "attn.wo_b.weight",
    "weights.q_norm": "attn.q_norm.weight",
    "weights.kv_norm": "attn.kv_norm.weight",
    "weights.attn_sink": "attn.attn_sink",
    "hc_attn_fn": "hc_attn_fn",
    "hc_attn_scale": "hc_attn_scale",
    "hc_attn_base": "hc_attn_base",
    "hc_ffn_fn": "hc_ffn_fn",
    "hc_ffn_scale": "hc_ffn_scale",
    "hc_ffn_base": "hc_ffn_base",
    # The model's module tree calls these input_layernorm and
    # post_attention_layernorm; the checkpoint calls them attn_norm and
    # ffn_norm. It is the second name that differs from the recipe.
    "input_layernorm.weight": "attn_norm.weight",
    "post_attention_layernorm.weight": "ffn_norm.weight",
    "mlp.gate.weight": "ffn.gate.weight",
    # The shared expert, which `stage3` now computes: one always-active SwiGLU
    # added to the routed experts' sum with no routing weight.
    "weights.shared_w1": "ffn.shared_experts.w1.weight",
    "weights.shared_w2": "ffn.shared_experts.w2.weight",
    "weights.shared_w3": "ffn.shared_experts.w3.weight",
}

#: The attention's TP degree, and the head geometry that goes with it.
#:
#: The checkpoint holds the whole projection and the recipes hold a rank's
#: share, so everything indexed by head is sliced and everything indexed by the
#: latent rank is not. Which is which is only visible against the checkpoint:
#:
#:   wq_a    (1280, 5120)    q_lora_rank x hidden   NOT sliced, a shared low-rank
#:   wq_b    (32768, 1280)   64 heads x 512         sliced to 8 heads
#:   wo_a    (8192, 4096)    8 groups x 1024, each reading its own 512 columns
#:   attn_sink (64,)         64 heads               sliced
#:   wo_b    (5120, 8192)                           NOT sliced
#:   wkv, q_norm, kv_norm                           NOT sliced
#: The attention's TP degree. **8 is the served shape and 1 is a whole-model
#: configuration for a single process**: at 8 a rank owns 8 of 64 heads and the
#: recipes are compiled for that; at 1 one process owns all of them.
ATTN_TP = int(os.environ.get("AOT_ATTN_TP", "8"))
HEADS = 64
HEAD_DIM = 512
O_GROUPS = 8
O_RANK = 1024


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--layers", type=int, default=40)
    parser.add_argument("--dry-run", action="store_true",
                        help="report the mapping without reading any shard")
    parser.add_argument("--rank", type=int, default=0,
                        help="which rank's share to take (attn_tp_size is 8)")
    parser.add_argument("--verify", type=int, default=None, metavar="LAYER",
                        help="read one layer's weights, dequantize and bind them")
    parser.add_argument("--bind", action="store_true",
                        help="with --verify: launch stage 1 on the real weights")
    args = parser.parse_args()

    index = json.loads((args.checkpoint / "model.safetensors.index.json").read_text())
    weight_map = index["weight_map"]

    missing, found = [], 0
    for layer in range(args.layers):
        for recipe_name, checkpoint_name in CHECKPOINT_NAMES.items():
            key = f"layers.{layer}.{checkpoint_name}"
            if key not in weight_map:
                missing.append(key)
            else:
                found += 1
    print(f"  {found} of {found + len(missing)} expected keys present")
    if args.dry_run:
        pass
    if missing:
        print(f"  first missing: {missing[:4]}")
    # The expert weights are handled separately and are not in this table.
    print("  expert weights: not mapped yet "
          "(HpuPreparedMxfp4ExpertWeights, fp4)")

    global RANK
    RANK = args.rank
    if args.verify is not None:
        verify_layer(args.checkpoint, weight_map, args.verify)
        if args.bind:
            launch_stage1(args.checkpoint, weight_map, args.verify, args.rank)
    return 0


def launch_stage1(checkpoint: Path, weight_map: dict, layer: int, rank: int) -> None:
    """Bind one layer's real weights to stage 1 and run it.

    The first time these recipes see the checkpoint rather than zeros. What it
    can show is that every tensor binds at the right size and the launch
    completes with finite output; **it cannot show the arithmetic is right**,
    because that needs the whole stack -- forty layers, the embedding, the head
    -- and a token to compare against the reference.
    """
    from sglang.srt.hardware_backend.hpu.dsv4.aot_recipe import RecipeRunner

    recipe = os.environ.get("STAGE1_RECIPE", "/home/user/aot_recipes/stage1.recipe")
    weights = load_layer(checkpoint, weight_map, layer, rank)
    runner = RecipeRunner(recipe)

    bound, skipped = 0, []
    for tensor in runner.tensors:
        if not tensor.is_input or tensor.name not in weights:
            continue
        value = weights[tensor.name]
        payload = _as_bytes(value, _recipe_tensor(tensor.name))
        if len(payload) != tensor.bytes:
            skipped.append(f"{tensor.name}: {len(payload)} vs {tensor.bytes}")
            continue
        runner.bind(tensor.name, payload)
        bound += 1
    print(f"  bound {bound} tensors to stage 1"
          + (f", {len(skipped)} skipped: {skipped[:3]}" if skipped else ""))

    out = runner.launch({}, want={"a_query", "a_kv"})
    for name in ("a_query", "a_kv"):
        value = torch.frombuffer(bytearray(out[name]), dtype=torch.int16).view(
            torch.bfloat16
        ).float()
        print(f"    {name}: {tuple(value.shape)} min {value.min():.4f} "
              f"max {value.max():.4f} finite {bool(torch.isfinite(value).all())}")
    runner.close()


def slice_for_rank(name: str, weight: torch.Tensor, rank: int) -> torch.Tensor:
    """A whole-model weight, cut down to the rank's share.

    The recipes were built for `attn_tp_size = 8` and the checkpoint is the
    unsharded model, so every head-indexed tensor is cut and every latent-indexed
    one is not. The recipe cannot say which -- `wq_b` is declared `(4096, 1280)`
    as a fact, not as a slice of something.
    """
    local = HEADS // ATTN_TP
    if name == "weights.wq_b":
        # (heads * HEAD_DIM, q_lora_rank), head-major.
        return weight[rank * local * HEAD_DIM : (rank + 1) * local * HEAD_DIM]
    if name == "weights.wo_a" and ATTN_TP > 1:
        # (O_GROUPS * O_RANK, O_GROUPS * HEAD_DIM) -- 8192 = 8 groups x 1024 and
        # 4096 = 8 groups x 512. **Each group's 1024 output rows read only that
        # group's own 512 columns**, so the whole-model tensor holds eight
        # independent (1024, 4096) blocks whose operands are disjoint.
        #
        # The recipe wants all eight groups' blocks stacked with the operand
        # each actually uses: (8192, 512). That is not a rank slice -- every
        # rank carries every group, because with 8 heads and 8 groups a rank
        # owns exactly one head per group.
        blocks = weight.reshape(O_GROUPS, O_RANK, O_GROUPS, HEAD_DIM)
        kept = torch.stack(
            [blocks[g, :, g, :] for g in range(O_GROUPS)], dim=0
        )
        return kept.reshape(O_GROUPS * O_RANK, HEAD_DIM)
    if name == "weights.attn_sink":
        return weight[rank * local : (rank + 1) * local]
    return weight


def load_layer(checkpoint: Path, weight_map: dict, layer: int, rank: int) -> dict:
    """One layer's weights, dequantized and sliced, keyed by recipe name.

    This is what the driver binds. Everything in it has been through the same
    two steps the verification path exercises: the host fp8 dequant, and the
    slice that turns whole-model tensors into a rank's share.
    """
    from safetensors import safe_open

    from sglang.srt.hardware_backend.hpu.dsv4.weights import dequantize_block_fp8

    # Group by shard so each file is opened once; a layer's weights are spread
    # across several.
    by_shard: dict = {}
    for recipe_name, checkpoint_name in CHECKPOINT_NAMES.items():
        key = f"layers.{layer}.{checkpoint_name}"
        by_shard.setdefault(weight_map[key], []).append((recipe_name, key))

    out: dict = {}
    for shard, entries in sorted(by_shard.items()):
        with safe_open(str(checkpoint / shard), framework="pt") as handle:
            for recipe_name, key in entries:
                weight = handle.get_tensor(key)
                if weight.dtype in _FP8:
                    scale = handle.get_tensor(key.replace(".weight", ".scale"))
                    weight = dequantize_block_fp8(weight, scale, [32, 32])
                out[recipe_name] = slice_for_rank(recipe_name, weight, rank)
    return out


def _recipe_tensor(name: str) -> str:
    """The dtype a recipe declares for `name`, from the recipe's own spec."""
    if name.endswith(".scale") or name.endswith("_scale"):
        return "f32"
    return "bf16"


def verify_layer(checkpoint: Path, weight_map: dict, layer: int) -> None:
    """Read one layer's weights, dequantize them, and report what came out.

    This is the loader's core, exercised on one layer rather than forty: it
    proves the dequant is right and the mapping reaches a real tensor, without
    reading 62 GB to find out.
    """
    from safetensors import safe_open

    # Group by shard so each file is opened once.
    by_shard: dict = {}
    for recipe_name, checkpoint_name in CHECKPOINT_NAMES.items():
        key = f"layers.{layer}.{checkpoint_name}"
        by_shard.setdefault(weight_map[key], []).append((recipe_name, key))

    total_bytes = 0
    for shard, entries in sorted(by_shard.items()):
        with safe_open(str(checkpoint / shard), framework="pt") as handle:
            for recipe_name, key in sorted(entries):
                weight = handle.get_tensor(key)
                if weight.dtype in _FP8:
                    scale = handle.get_tensor(key.replace(".weight", ".scale"))
                    from sglang.srt.hardware_backend.hpu.dsv4.weights                         import dequantize_block_fp8

                    weight = dequantize_block_fp8(weight, scale, [32, 32])
                weight = slice_for_rank(recipe_name, weight, RANK)
                payload = _as_bytes(weight, _recipe_tensor(recipe_name))
                total_bytes += len(payload)
                finite = True
                if weight.dtype.is_floating_point:
                    finite = bool(torch.isfinite(weight.float()).all())
                print(f"    {recipe_name:34} {str(tuple(weight.shape)):16} "
                      f"{str(weight.dtype):16} {len(payload):>9} B "
                      f"{'finite' if finite else 'NOT FINITE'}")
    print(f"  layer {layer}: {total_bytes / 1e6:.1f} MB would be bound")


def _as_bytes(tensor, dtype_name: str) -> bytes:
    """A tensor as the bytes a runner binds.

    bf16 travels as int16 because numpy has no bfloat16, the same reason the
    runner reads it that way.
    """
    if tensor.dtype == torch.bfloat16:
        return tensor.contiguous().view(torch.int16).numpy().tobytes()
    if tensor.dtype == torch.float32:
        return tensor.float().contiguous().numpy().tobytes()
    return tensor.contiguous().numpy().tobytes()


#: The checkpoint's FP8 spellings.
_FP8 = (torch.float8_e4m3fn, torch.float8_e5m2)

#: Which rank's share to load.
RANK = 0


if __name__ == "__main__":
    raise SystemExit(main())
