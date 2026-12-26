"""Check the AOT MiniMax-H3 block stack (``minimax_h3_aot.MiniMaxH3AotBlocks``) against the eager TP blocks, one
forward of the real model on a real-sized packed sequence, every rank holding its TP shard of the checkpoint.

  python -m torch.distributed.run --nproc-per-node 2 devtools/hpu/minimax_h3_aot_tp_check.py \\
      --recipes /data/minimax-h3/aot-tp2 --short-edge 256 --seconds 4 [--precision fp8] [--repeats 1]

Runs ``MiniMaxH3DiTModel.forward`` eagerly, then with the AOT blocks, on the same inputs (random latents and text
embeddings, the t2va packed layout of the request shape); prints the cosine of the hidden states entering the final
layer and of the logits, and the wall time of each forward. Gaudi env as devtools/hpu/minimax_h3_serve.sh, plus
SGLANG_DIFFUSION_HPU_NATIVE_DIR (hpu_runtime_pt2) and HABANA_VISIBLE_MODULES for the ranks' cards.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import os
import time
from collections import defaultdict

import torch
from safetensors import safe_open

_TEXT_WIDTH = 5120


def _load(model: torch.nn.Module, ckpt_dir: str) -> None:
    """Every parameter and checkpoint buffer through its weight loader (which takes this rank's TP shard)."""
    from sglang.multimodal_gen.runtime.loader.weight_utils import default_weight_loader

    with open(os.path.join(ckpt_dir, "model.safetensors.index.json")) as f:
        weight_map = json.load(f)["weight_map"]
    targets = dict(model.named_parameters())
    targets.update((n, b) for n, b in model.named_buffers() if n in weight_map)
    by_file = defaultdict(list)
    for name in targets:
        by_file[weight_map[name]].append(name)
    for file, names in sorted(by_file.items()):
        with safe_open(os.path.join(ckpt_dir, file), "pt") as f:
            for name in names:
                target, tensor = targets[name], f.get_tensor(name)
                if isinstance(target, torch.nn.Parameter):
                    target.weight_loader(target, tensor) if hasattr(target, "weight_loader") else default_weight_loader(target, tensor)
                else:
                    target.copy_(tensor)


def _shape(short_edge: int, seconds: float) -> dict:
    from sglang.multimodal_gen.runtime.pipelines_core.stages.model_specific_stages.minimax_h3.constants import (
        MINIMAX_H3_SUPPORTED_FPS,
    )
    from sglang.multimodal_gen.runtime.pipelines_core.stages.model_specific_stages.minimax_h3.resolved_plan import (
        minimax_h3_resolve_spatial_shape,
    )
    from sglang.multimodal_gen.runtime.pipelines_core.stages.model_specific_stages.minimax_h3.time_request import (
        minimax_h3_align_frame_count,
        minimax_h3_audio_latent_t,
        minimax_h3_video_latent_t,
    )

    spatial = minimax_h3_resolve_spatial_shape(width=16, height=9, base_short_edge=short_edge)
    frames = minimax_h3_align_frame_count(int(round(seconds * MINIMAX_H3_SUPPORTED_FPS)))
    return {
        "latent_t": minimax_h3_video_latent_t(frames),
        "latent_h": spatial["height"] // 16,
        "latent_w": spatial["width"] // 16,
        "audio_t": minimax_h3_audio_latent_t(frames / MINIMAX_H3_SUPPORTED_FPS),
    }


def _stats(name: str, ref: torch.Tensor, got: torch.Tensor) -> None:
    ref, got = ref.detach().double().cpu().reshape(-1), got.detach().double().cpu().reshape(-1)
    cosine = torch.nn.functional.cosine_similarity(ref, got, dim=0).item()
    relative = ((ref - got).norm() / ref.norm()).item()
    print(f"  {name:34s} cosine {cosine:.6f}  rel L2 {relative:.3e}  finite {bool(torch.isfinite(got).all())}", flush=True)


def _per_block(model, kwargs: dict, recipes: str, rank: int, forward, *, dump_dir: str | None) -> None:
    """Every block's AOT output against the eager block's, from the eager block's input."""
    from sglang.multimodal_gen.runtime.models.dits.minimax_h3_aot import MiniMaxH3AotBlocks

    seen = []

    def record(_module, args, block_kwargs, output):
        seen.append((args[0].detach().clone(), output.detach().clone(), block_kwargs))

    hooks = [block.register_forward_hook(record, with_kwargs=True) for block in model.blocks]
    model.aot_blocks, aot = None, model.aot_blocks
    forward()
    for hook in hooks:
        hook.remove()
    model.aot_blocks = aot
    for index, (x, want, block_kwargs) in enumerate(seen):
        one = MiniMaxH3AotBlocks(recipes)
        got = one.forward(
            torch.nn.ModuleList([model.blocks[index]]),
            model.arch,
            hidden=x,
            adaln_input=block_kwargs["adaln_input"],
            combined_indices=block_kwargs["combined_indices"],
            rope_cache=block_kwargs["rope_cache"][0],
            live_rows=block_kwargs["cu_seqlens_host"][1],
        ).clone()
        torch.hpu.synchronize()
        if rank == 0:
            live = block_kwargs["cu_seqlens_host"][1]
            _stats(f"block {index} update", want[:live] - x[:live], got[:live] - x[:live])
            if dump_dir is not None:
                os.makedirs(dump_dir, exist_ok=True)
                saved = {"hidden_in": x, "eager": want, "aot": got, "live": live,
                         "adaln_input": block_kwargs["adaln_input"],
                         "combined_indices": block_kwargs["combined_indices"],
                         "rope_cache": block_kwargs["rope_cache"][0]}
                torch.save({k: v.cpu() if isinstance(v, torch.Tensor) else v for k, v in saved.items()},
                           os.path.join(dump_dir, f"block{index}.pt"))
        del one


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", default="/data/MiniMax-H3/FL2VA/transformer")
    parser.add_argument("--recipes", required=True)
    parser.add_argument("--short-edge", type=int, default=256)
    parser.add_argument("--seconds", type=float, default=4.0)
    parser.add_argument("--text-len", type=int, default=19)
    parser.add_argument("--precision", choices=["bf16", "fp8"], default="bf16")
    parser.add_argument("--repeats", type=int, default=1, help="timed forwards each way after the compared one")
    parser.add_argument("--layers", type=int, default=0, help="only the first N blocks (default: all)")
    parser.add_argument("--per-block", action="store_true",
                        help="also each block alone on the eager stack's input to it (a recipe directory holding "
                             "only the request's bucket keeps the 50 one-block programs small)")
    parser.add_argument("--dump-dir", help="with --per-block: save each block's inputs and both outputs here (rank 0)")
    args = parser.parse_args()

    import habana_frameworks.torch  # noqa: F401  (registers the hpu device)

    from sglang.multimodal_gen.configs.models.dits.minimax_h3 import MiniMaxH3DiTConfig
    from sglang.multimodal_gen.runtime.distributed.parallel_state import (
        get_tp_rank,
        maybe_init_distributed_environment_and_model_parallel,
    )
    from sglang.multimodal_gen.runtime.layers.attention.backends.hpu_fused_sdpa import HPUFusedSDPABackend
    from sglang.multimodal_gen.runtime.layers.quantization.fp8 import Fp8Config
    from sglang.multimodal_gen.runtime.models.dits import minimax_h3 as h3
    from sglang.multimodal_gen.runtime.models.dits.minimax_h3_aot import MiniMaxH3AotBlocks
    from sglang.multimodal_gen.runtime.pipelines_core.stages.model_specific_stages.minimax_h3.denoise_loop import (
        MINIMAX_H3_AUDIO_ROW_WIDTH,
        MINIMAX_H3_VIDEO_ROW_WIDTH,
        MiniMaxH3DenoiseBranch,
    )
    from sglang.multimodal_gen.runtime.pipelines_core.stages.model_specific_stages.minimax_h3.packed_sequence import (
        minimax_h3_packed_sequence,
    )
    from sglang.multimodal_gen.runtime.utils.quantization_utils import process_model_weights_after_loading

    world = int(os.environ["WORLD_SIZE"])
    maybe_init_distributed_environment_and_model_parallel(tp_size=world, sp_size=1)
    rank = get_tp_rank()
    log = print if rank == 0 else (lambda *a, **k: None)

    started = time.perf_counter()
    quant = Fp8Config() if args.precision == "fp8" else None
    config = MiniMaxH3DiTConfig()
    if args.layers:
        config.arch_config = dataclasses.replace(config.arch_config, num_layers=args.layers)
    with torch.device("hpu"):
        model = h3.MiniMaxH3DiTModel(config=config, hf_config={}, quant_config=quant)
    _load(model, args.model)
    if quant is not None:
        process_model_weights_after_loading(model)
    model.post_load_weights()
    model = model.eval()
    for module in model.modules():
        if isinstance(module, h3.MiniMaxH3Attention):
            module._set_attention_backend(HPUFusedSDPABackend)
    model._resolved_attention_backend = HPUFusedSDPABackend
    torch.hpu.synchronize()
    log(f"TP{world} {args.precision} model loaded in {time.perf_counter() - started:.0f} s", flush=True)

    shape = _shape(args.short_edge, args.seconds)
    packed = minimax_h3_packed_sequence(text_len=args.text_len, include_keyframe_cond=False, **shape)
    generator = torch.Generator().manual_seed(1)
    text = (torch.randn(args.text_len, _TEXT_WIDTH, generator=generator) * 4).to(torch.bfloat16)
    video = torch.randn(int(packed["img_pos"].numel()), MINIMAX_H3_VIDEO_ROW_WIDTH, generator=generator)
    audio = torch.randn(int(packed["audio_pos"].numel()), MINIMAX_H3_AUDIO_ROW_WIDTH, generator=generator)
    branch = MiniMaxH3DenoiseBranch(packed=packed, text_embeddings=text, token_tags=packed["token_tags"],
                                    device=torch.device("hpu"))
    plan = branch.prepare_timestep_plan(video_timesteps=[0.75], audio_timesteps=[0.6], imgvid_cond_noise_aug=0.0,
                                        audio_ref_cond_noise_aug=0.0)
    kwargs = branch.forward_kwargs(video_rows=video.to("hpu"), audio_rows=audio.to("hpu"), step_timesteps=plan[0])
    log(f"{args.short_edge}p {args.seconds:g} s: {int(packed['seq_len'])} packed rows", flush=True)

    captured = []
    model.final_layer.register_forward_pre_hook(lambda _m, inputs: captured.append(inputs[0].detach().clone()))

    def forward(inputs: dict = kwargs) -> tuple:
        torch.hpu.synchronize()
        begin = time.perf_counter()
        with torch.no_grad():
            out = model(**inputs)
        torch.hpu.synchronize()
        return out, time.perf_counter() - begin

    def cpu(out: tuple) -> tuple:
        return tuple(t.detach().cpu() for t in out)

    def peak_gb() -> float:
        return torch.hpu.max_memory_allocated() / 2**30

    # The AOT forward first, then its buffers released: at the largest buckets the eager stack's attention leaves
    # the allocator too fragmented to place the AOT buffers after it.
    torch.hpu.reset_peak_memory_stats()
    model.aot_blocks = MiniMaxH3AotBlocks(args.recipes)
    (aot_video, aot_audio), first_s = forward()
    aot_video, aot_audio = cpu((aot_video, aot_audio))
    aot_hidden = captured.pop().cpu()
    log(f"AOT forward {first_s:.2f} s (first, binds the program); peak {peak_gb():.1f} GiB allocated", flush=True)
    model.aot_blocks = None
    torch.hpu.synchronize()
    torch.hpu.reset_peak_memory_stats()
    (eager_video, eager_audio), eager_s = forward()
    eager_video, eager_audio = cpu((eager_video, eager_audio))
    eager_hidden = captured.pop().cpu()
    log(f"eager forward {eager_s:.2f} s; peak {peak_gb():.1f} GiB allocated", flush=True)
    # The noise floor: the eager blocks again on latents perturbed by half a BF16 ulp, which is what one rounding
    # difference does after the stack.
    x = kwargs["x"]
    noise = torch.randn(x.shape, generator=torch.Generator().manual_seed(2)).to(x.device, x.dtype)
    (floor_video, floor_audio), _ = forward(dict(kwargs, x=x + x * noise * 2.0**-9))
    floor_video, floor_audio = cpu((floor_video, floor_audio))
    floor_hidden = captured.pop().cpu()
    if rank == 0:
        _stats("hidden into the final layer", eager_hidden, aot_hidden)
        _stats("video logits", eager_video, aot_video)
        _stats("audio logits", eager_audio, aot_audio)
        _stats("noise floor: hidden", eager_hidden, floor_hidden)
        _stats("noise floor: video logits", eager_video, floor_video)
        _stats("noise floor: audio logits", eager_audio, floor_audio)
    if args.per_block:
        _per_block(model, kwargs, args.recipes, rank, forward, dump_dir=args.dump_dir)
    aot = MiniMaxH3AotBlocks(args.recipes) if args.repeats else None
    for _ in range(args.repeats):
        model.aot_blocks = None
        _, eager_s = forward()
        model.aot_blocks = aot
        _, aot_s = forward()
        captured.clear()
        log(f"forward: eager {eager_s:.2f} s, AOT {aot_s:.2f} s", flush=True)


if __name__ == "__main__":
    main()
