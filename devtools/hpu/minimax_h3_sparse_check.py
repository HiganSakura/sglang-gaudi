"""MiniMax-H3 block-sparse attention against dense, on the AOT block stack of the real model.

One forward of the DiT on a packed sequence whose video rows come from a real clip (VAE-encoded, then noised to
--sigma as the flow schedule does) or from noise; the AOT stack runs dense, dense on input perturbed by half a BF16
ulp (the rounding noise floor), and sparse (the recipes' attention_sparse). Prints cosine / relative error of the
hidden states entering the final layer and of the logits, and each forward's wall time. --compare DIR instead runs
DIR's dense forward (say, flash-tile attention) against --recipes' (compiled with the same kernel library).

  python -m torch.distributed.run --nproc-per-node 2 devtools/hpu/minimax_h3_sparse_check.py \\
      --recipes /data/minimax-h3/aot-tp2-exp --short-edge 768 --seconds 5 \\
      --video CLIP.mp4 [--crop-left-half] --sigma 0.5

Gaudi env as devtools/hpu/minimax_h3_serve.sh, plus SGLANG_DIFFUSION_HPU_NATIVE_DIR and HABANA_VISIBLE_MODULES.
The recipes need the request's bucket only (dense and attention_sparse).
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import subprocess
import time

import numpy as np
import torch

_HERE = os.path.dirname(os.path.abspath(__file__))


def _tp_check():
    spec = importlib.util.spec_from_file_location("minimax_h3_aot_tp_check", os.path.join(_HERE, "minimax_h3_aot_tp_check.py"))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _clip_frames(path: str, width: int, height: int, frames: int, crop_left_half: bool) -> np.ndarray:
    """[frames, height, width, 3] uint8 at 24 fps; --crop-left-half takes the left of a side-by-side comparison."""
    filters = (["crop=iw/2:ih:0:0"] if crop_left_half else []) + [
        f"scale={width}:{height}:flags=lanczos", "fps=24", "setsar=1"]
    raw = subprocess.run(
        ["ffmpeg", "-v", "error", "-i", path, "-vf", ",".join(filters), "-frames:v", str(frames),
         "-f", "rawvideo", "-pix_fmt", "rgb24", "-"],
        check=True, capture_output=True).stdout
    got = len(raw) // (width * height * 3)
    if got != frames:
        raise RuntimeError(f"{path} gave {got} frames at {width}x{height}, {frames} needed")
    return np.frombuffer(raw, dtype=np.uint8).reshape(frames, height, width, 3)


def _video_rows(args, shape: dict, expected: int) -> torch.Tensor:
    from safetensors.torch import load_file

    from sglang.multimodal_gen.configs.models.vaes.minimax_h3_video import MiniMaxH3VideoVAEConfig
    from sglang.multimodal_gen.runtime.models.vaes.minimax_h3 import MiniMaxH3VideoVAE
    from sglang.multimodal_gen.runtime.pipelines_core.stages.model_specific_stages.minimax_h3.reference_encoding import (
        minimax_h3_encode_reference_video_rows,
    )

    from sglang.multimodal_gen.runtime.pipelines_core.stages.model_specific_stages.minimax_h3.time_request import (
        minimax_h3_align_frame_count,
    )

    # The DiT's latent grid is 16 pixels a row/column (VAE x8, patch x2).
    count = minimax_h3_align_frame_count(int(round(args.seconds * 24)))
    frames = _clip_frames(args.video, shape["latent_w"] * 16, shape["latent_h"] * 16, count, args.crop_left_half)
    config = MiniMaxH3VideoVAEConfig()
    # The latent statistics live in the checkpoint's config.json (the pipeline loader injects them).
    with open(os.path.join(args.vae_dir, "config.json")) as f:
        stats = json.load(f)
    config.arch_config.latents_mean = stats["latents_mean"]
    config.arch_config.latents_std = stats["latents_std"]
    vae = MiniMaxH3VideoVAE(config).eval()
    vae.load_state_dict(load_file(os.path.join(args.vae_dir, "source", "model.safetensors")), strict=False)
    vae = vae.to("hpu")
    with torch.no_grad():
        rows, *_ = minimax_h3_encode_reference_video_rows(vae, frames, config.arch_config)
    del vae
    torch.hpu.synchronize()
    if rows.shape[0] != expected:
        raise RuntimeError(f"the clip encodes to {rows.shape[0]} video rows, the layout has {expected}")
    noise = torch.randn(rows.shape, generator=torch.Generator().manual_seed(3))
    return rows, noise


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", default="/data/MiniMax-H3/Ref2VA/transformer")
    parser.add_argument("--vae-dir", default="/data/MiniMax-H3/Ref2VA/video_vae")
    parser.add_argument("--recipes", required=True)
    parser.add_argument("--short-edge", type=int, default=768)
    parser.add_argument("--seconds", type=float, default=5.0)
    parser.add_argument("--text-len", type=int, default=64)
    parser.add_argument("--video", help="a clip to encode for the video rows (default: noise)")
    parser.add_argument("--crop-left-half", action="store_true", help="--video is a side-by-side comparison")
    parser.add_argument("--sigma", type=float, default=0.5, help="noise level of the video rows (flow schedule)")
    parser.add_argument("--drift-sigma", type=float,
                        help="with --row-shift: instead compare two seed forwards' row maxima, at --sigma and at this "
                             "(the drift a shift would see between denoise steps)")
    parser.add_argument("--row-shift", action="store_true",
                        help="instead: a seed forward then a shift forward (recipes from h3_aot --row-shift) on the same "
                             "input, against the dense one")
    parser.add_argument("--compare", help="instead: this recipe directory's dense forward against --recipes'")
    args = parser.parse_args()

    import habana_frameworks.torch  # noqa: F401  (registers the hpu device)

    from sglang.multimodal_gen.configs.models.dits.minimax_h3 import MiniMaxH3DiTConfig
    from sglang.multimodal_gen.runtime.distributed.parallel_state import (
        get_tp_rank,
        maybe_init_distributed_environment_and_model_parallel,
    )
    from sglang.multimodal_gen.runtime.layers.attention.backends.hpu_fused_sdpa import HPUFusedSDPABackend
    from sglang.multimodal_gen.runtime.models.dits import minimax_h3 as h3
    from sglang.multimodal_gen.runtime.models.dits.minimax_h3_aot import MiniMaxH3AotBlocks
    from sglang.multimodal_gen.runtime.pipelines_core.stages.model_specific_stages.minimax_h3.denoise_loop import (
        MINIMAX_H3_AUDIO_ROW_WIDTH,
        MiniMaxH3DenoiseBranch,
    )
    from sglang.multimodal_gen.runtime.pipelines_core.stages.model_specific_stages.minimax_h3.packed_sequence import (
        minimax_h3_packed_sequence,
    )

    tp_check = _tp_check()
    world = int(os.environ["WORLD_SIZE"])
    maybe_init_distributed_environment_and_model_parallel(tp_size=world, sp_size=1)
    rank = get_tp_rank()
    log = print if rank == 0 else (lambda *a, **k: None)

    started = time.perf_counter()
    with torch.device("hpu"):
        model = h3.MiniMaxH3DiTModel(config=MiniMaxH3DiTConfig(), hf_config={}, quant_config=None)
    tp_check._load(model, args.model)
    model.post_load_weights()
    model = model.eval()
    # As the TP check: the backend is chosen here, not from server args (none in this process).
    for module in model.modules():
        if isinstance(module, h3.MiniMaxH3Attention):
            module._set_attention_backend(HPUFusedSDPABackend)
    model._resolved_attention_backend = HPUFusedSDPABackend
    torch.hpu.synchronize()
    log(f"TP{world} model loaded in {time.perf_counter() - started:.0f} s", flush=True)

    shape = tp_check._shape(args.short_edge, args.seconds)
    packed = minimax_h3_packed_sequence(text_len=args.text_len, include_keyframe_cond=False, **shape)
    generator = torch.Generator().manual_seed(1)
    text = (torch.randn(args.text_len, tp_check._TEXT_WIDTH, generator=generator) * 4).to(torch.bfloat16)
    video_count = int(packed["img_pos"].numel())
    if args.video:
        clean, noise = _video_rows(args, shape, video_count)
    else:
        clean, noise = torch.randn(video_count, 96, generator=generator), torch.zeros(video_count, 96)
    video = (1.0 - args.sigma) * clean + args.sigma * noise
    audio = torch.randn(int(packed["audio_pos"].numel()), MINIMAX_H3_AUDIO_ROW_WIDTH, generator=generator)
    branch = MiniMaxH3DenoiseBranch(packed=packed, text_embeddings=text, token_tags=packed["token_tags"],
                                    device=torch.device("hpu"))
    plan = branch.prepare_timestep_plan(video_timesteps=[args.sigma], audio_timesteps=[1.0],
                                        imgvid_cond_noise_aug=0.0, audio_ref_cond_noise_aug=0.0)
    kwargs = branch.forward_kwargs(video_rows=video.to("hpu"), audio_rows=audio.to("hpu"), step_timesteps=plan[0])
    log(f"{args.short_edge}p {args.seconds:g} s, video rows {'from ' + args.video if args.video else 'noise'} at "
        f"sigma {args.sigma}: {int(packed['seq_len'])} packed rows", flush=True)

    captured = []
    model.final_layer.register_forward_pre_hook(lambda _m, inputs: captured.append(inputs[0].detach().clone()))
    model.aot_blocks = MiniMaxH3AotBlocks(args.recipes)

    def forward(sparse: bool, inputs: dict = kwargs, first_step: bool = True) -> tuple:
        model._h3_sparse_attention_now = lambda: sparse
        model._h3_first_denoise_step = lambda: first_step
        torch.hpu.synchronize()
        begin = time.perf_counter()
        with torch.no_grad():
            out = model(**inputs)
        torch.hpu.synchronize()
        seconds = time.perf_counter() - begin
        return tuple(t.detach().cpu() for t in out) + (captured.pop().cpu(), seconds)

    if args.row_shift and args.drift_sigma is not None:
        plan2 = branch.prepare_timestep_plan(video_timesteps=[args.drift_sigma], audio_timesteps=[1.0],
                                             imgvid_cond_noise_aug=0.0, audio_ref_cond_noise_aug=0.0)
        video2 = (1.0 - args.drift_sigma) * clean + args.drift_sigma * noise
        kwargs2 = branch.forward_kwargs(video_rows=video2.to("hpu"), audio_rows=audio.to("hpu"),
                                        step_timesteps=plan2[0])
        _row_max_drift(model, forward, kwargs, kwargs2, args, log)
        return
    if args.row_shift:
        _check_row_shift(model, forward, tp_check, rank, log)
        return
    if args.compare:
        _compare_recipes(model, forward, kwargs, tp_check, rank, log, args.compare)
        return
    forward(False)
    forward(True)
    dense_video, dense_audio, dense_hidden, dense_s = forward(False)
    x = kwargs["x"]
    noise = torch.randn(x.shape, generator=torch.Generator().manual_seed(2)).to(x.device, x.dtype)
    floor_video, floor_audio, floor_hidden, _ = forward(False, dict(kwargs, x=x + x * noise * 2.0**-9))
    sparse_video, sparse_audio, sparse_hidden, sparse_s = forward(True)
    log(f"AOT forward: dense {dense_s:.2f} s, sparse {sparse_s:.2f} s "
        f"(sparse attention {model.aot_blocks.sparse_window})", flush=True)
    if rank == 0:
        tp_check._stats("noise floor: hidden", dense_hidden, floor_hidden)
        tp_check._stats("noise floor: video logits", dense_video, floor_video)
        tp_check._stats("noise floor: audio logits", dense_audio, floor_audio)
        tp_check._stats("sparse: hidden", dense_hidden, sparse_hidden)
        tp_check._stats("sparse: video logits", dense_video, sparse_video)
        tp_check._stats("sparse: audio logits", dense_audio, sparse_audio)


def _compare_recipes(model, forward, kwargs, tp_check, rank: int, log, other: str) -> None:
    """Dense forwards of --recipes, of the same on input perturbed by half a BF16 ulp, then of ``other``'s."""
    from sglang.multimodal_gen.runtime.models.dits.minimax_h3_aot import MiniMaxH3AotBlocks

    forward(False)
    ref_video, ref_audio, ref_hidden, ref_s = forward(False)
    x = kwargs["x"]
    noise = torch.randn(x.shape, generator=torch.Generator().manual_seed(2)).to(x.device, x.dtype)
    floor_video, floor_audio, floor_hidden, _ = forward(False, dict(kwargs, x=x + x * noise * 2.0**-9))
    # One stack's buffers at a time: the card holds the TP model and little else.
    model.aot_blocks = None
    torch.hpu.synchronize()
    model.aot_blocks = MiniMaxH3AotBlocks(other)
    forward(False)
    video, audio, hidden, seconds = forward(False)
    log(f"AOT dense forward: --recipes {ref_s:.2f} s, {other} {seconds:.2f} s "
        f"(flash tiles {model.aot_blocks.flash_tiles})", flush=True)
    if rank == 0:
        tp_check._stats("noise floor: hidden", ref_hidden, floor_hidden)
        tp_check._stats("noise floor: video logits", ref_video, floor_video)
        tp_check._stats("noise floor: audio logits", ref_audio, floor_audio)
        tp_check._stats("compared: hidden", ref_hidden, hidden)
        tp_check._stats("compared: video logits", ref_video, video)
        tp_check._stats("compared: audio logits", ref_audio, audio)


def _row_max_drift(model, forward, kwargs, kwargs2, args, log) -> None:
    """Rows' maxima of two exact (seed) forwards, at --sigma and --drift-sigma: how far each block's moved."""
    aot = model.aot_blocks
    maxima = []
    for inputs in (kwargs, kwargs2):
        forward(False, inputs, first_step=True)
        bucket, index = aot.shift_state
        maxima.append(aot._view(f"row_max_{index}", (len(aot.blocks), aot.shift_heads, bucket)).float().cpu().clone())
    live = int(aot.arena["live_rows"].cpu()[0])
    drift = (maxima[1][:, :, :live] - maxima[0][:, :, :live]).abs()
    total = drift[0].numel()
    log(f"row max drift, sigma {args.sigma} -> {args.drift_sigma}, {total} rows a block (this rank's heads):", flush=True)
    for block in range(drift.shape[0]):
        d = drift[block]
        log(f"  block {block:2d}: max {float(d.max()):7.2f}  rows > 4: {float((d > 4).sum()) / total:7.3%}  > 8: "
            f"{float((d > 8).sum()) / total:7.3%}  > 16: {float((d > 16).sum()) / total:7.3%}  "
            f"largest row max {float(maxima[0][block, :, :live].max()):.1f}", flush=True)


def _check_row_shift(model, forward, tp_check, rank: int, log) -> None:
    """Seed forward, then shift forwards on the same input: their maxima must agree and the outputs match."""
    aot = model.aot_blocks
    seed_video, _, seed_hidden, seed_s = forward(False, first_step=True)
    state = aot.shift_state
    count, heads = len(aot.blocks), aot.shift_heads
    bucket = state[0]
    seed_max = aot._view(f"row_max_{state[1]}", (count, heads, bucket)).float().cpu()
    log(f"seed forward {seed_s:.2f} s; maxima block 0 head 0 rows 0..4 {seed_max[0, 0, :5].tolist()}, "
        f"min {float(seed_max.min()):.2f} max {float(seed_max.max()):.2f}", flush=True)
    try:
        shift_video, _, shift_hidden, shift_s = forward(False, first_step=False)
    except RuntimeError as error:
        other = aot._view(f"row_max_{1 - state[1]}", (count, heads, bucket)).float().cpu()
        log(f"shift forward failed: {error}", flush=True)
        live = int(model.aot_blocks.arena["live_rows"].cpu()[0])
        diff = (other[:, :, :live] - seed_max[:, :, :live]).abs().nan_to_num(nan=1e9)
        for block in range(count):
            worst = diff[block].flatten().argmax()
            head, row = divmod(int(worst), live)
            if float(diff[block].max()) > 1e-3:
                log(f"  block {block}: drift {float(diff[block].max()):.3g} at head {head} row {row}: seed "
                    f"{float(seed_max[block, head, row]):.3f} shift-written {float(other[block, head, row]):.3f}; "
                    f"rows over 1: {int((diff[block] > 1).sum())}", flush=True)
        return
    shift_video, _, shift_hidden, shift_s = forward(False, first_step=False)
    log(f"shift forward {shift_s:.2f} s (seed {seed_s:.2f} s)", flush=True)
    if rank == 0:
        tp_check._stats("shift vs seed: hidden", seed_hidden, shift_hidden)
        tp_check._stats("shift vs seed: video logits", seed_video, shift_video)


if __name__ == "__main__":
    main()
