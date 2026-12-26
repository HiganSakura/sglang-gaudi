"""MiniMax-H3 video VAE on Gaudi against the CPU: decode one small latent both ways and compare.

Usage (one free card): HABANA_VISIBLE_MODULES=4 ... minimax_h3_vae_check.py /data/MiniMax-H3/FL2VA/video_vae
The HPU decode runs under BF16 autocast (the server's decode precision on Gaudi); the reference is FP32 on the CPU.

  --time: the served decode (decode_base, the config's tiling) of a request-sized latent instead, e.g. 768p 4 s
  --frames 32 --height 48 --width 84: wall time of --repeats warm decodes, and the top ops with --profile.
"""

import argparse
import os
import time

import torch
from safetensors.torch import load_file

from sglang.multimodal_gen.configs.models.vaes.minimax_h3_video import (
    MiniMaxH3VideoVAEConfig,
)
from sglang.multimodal_gen.runtime.models.vaes.minimax_h3 import MiniMaxH3VideoVAE


def _decode(vae, latent, device, dtype):
    vae = vae.to(device)
    with torch.no_grad(), torch.autocast(device_type=device, dtype=dtype, enabled=dtype != torch.float32):
        out = vae.decode(latent.to(device))
    out = out.sample if hasattr(out, "sample") else out
    return out.float().cpu()


def _time(vae, latent, args):
    vae = vae.to("hpu")
    latent = latent.to("hpu")

    def decode():
        with torch.no_grad(), torch.autocast(device_type="hpu", dtype=torch.bfloat16):
            out = vae.decode_base(latent)
        torch.hpu.synchronize()
        return out

    out = decode()
    print(f"output {tuple(out.shape)}, finite {bool(torch.isfinite(out).all())}", flush=True)
    for _ in range(args.repeats):
        start = time.perf_counter()
        decode()
        print(f"decode {time.perf_counter() - start:.2f} s", flush=True)
    if args.profile:
        from torch.profiler import ProfilerActivity, profile

        with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.HPU]) as prof:
            decode()
        print(prof.key_averages().table(sort_by="self_hpu_time_total", row_limit=30))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("vae_dir")
    parser.add_argument("--frames", type=int, default=2, help="latent frames")
    parser.add_argument("--height", type=int, default=8, help="latent rows")
    parser.add_argument("--width", type=int, default=14, help="latent columns")
    parser.add_argument("--time", action="store_true", help="time the served decode on the card only")
    parser.add_argument("--repeats", type=int, default=2)
    parser.add_argument("--profile", action="store_true", help="with --time: torch profiler table of one decode")
    args = parser.parse_args()

    import habana_frameworks.torch  # noqa: F401

    config = MiniMaxH3VideoVAEConfig()
    config.use_tiling = args.time
    vae = MiniMaxH3VideoVAE(config).eval()
    state = load_file(os.path.join(args.vae_dir, "source", "model.safetensors"))
    missing, unexpected = vae.load_state_dict(state, strict=False)
    print(f"loaded: {len(state)} tensors, missing {len(missing)}, unexpected {len(unexpected)}")
    for name in (missing[:5] + unexpected[:5]):
        print("  key", name)

    torch.manual_seed(0)
    latent = torch.randn(1, 24, args.frames, args.height, args.width)
    if args.time:
        _time(vae, latent, args)
        return
    reference = _decode(vae, latent, "cpu", torch.float32)
    got = _decode(vae, latent, "hpu", torch.bfloat16)
    err = (got - reference).abs()
    mse = float(((got - reference) ** 2).mean())
    peak = float(reference.abs().max())
    psnr = 10 * torch.log10(torch.tensor(peak**2 / max(mse, 1e-20))).item()
    print(f"output {tuple(reference.shape)}: max abs err {float(err.max()):.4f}, mean {float(err.mean()):.5f}, "
          f"psnr {psnr:.1f} dB, finite {bool(torch.isfinite(got).all())}")


if __name__ == "__main__":
    main()
