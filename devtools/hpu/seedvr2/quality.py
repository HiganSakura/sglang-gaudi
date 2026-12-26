"""Compare upscales of one H3 clip: bicubic vs SeedVR2 variants, at full resolution.

  python devtools/hpu/seedvr2/quality.py SOURCE_768P.mp4 BICUBIC.mp4 NAME=SR.mp4 [NAME=SR2.mp4 ...]
      --crops "x,y,w,h;..." --frames 24,72 --sheet OUT.png --json OUT.json [--side-by-side OUT.mp4]

Metrics per clip (luma unless stated):
- mafd: mean |frame t - frame t-1| (0-255), how much the picture changes over time;
- excess_flicker: mean | (sr_t - sr_t-1) - (bic_t - bic_t-1) |, temporal change the upscaler adds beyond bicubic;
  excess_peaks lists the worst frames (chunk seams show up here);
- hf_energy: mean |Laplacian|, a sharpness proxy; ratio to bicubic shows how much detail was added;
- roundtrip_psnr: downscale back to the source size (bicubic, antialiased) vs the source frames, RGB; how faithful
  the upscale stays to the 768p content (bicubic's own round trip is the ceiling).
The sheet: one row per (frame, crop), columns = bicubic then each named clip, crops at 1:1 pixels.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
import sys

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from upscale import read_frames  # noqa: E402


def _luma(x: np.ndarray) -> torch.Tensor:
    t = torch.from_numpy(x).float()
    return 0.299 * t[..., 0] + 0.587 * t[..., 1] + 0.114 * t[..., 2]


def temporal(frames: np.ndarray, ref: np.ndarray | None, batch: int = 16) -> dict:
    mafd, excess, n = 0.0, 0.0, 0
    per_frame = []
    prev = prev_ref = None
    for s in range(0, len(frames), batch):
        y = _luma(frames[s : s + batch])
        yr = _luma(ref[s : s + batch]) if ref is not None else None
        if prev is not None:
            y = torch.cat([prev, y])
            yr = torch.cat([prev_ref, yr]) if yr is not None else None
        d = y[1:] - y[:-1]
        mafd += d.abs().mean((1, 2)).sum().item()
        if yr is not None:
            e = (d - (yr[1:] - yr[:-1])).abs().mean((1, 2))
            excess += e.sum().item()
            per_frame += e.tolist()
        n += d.shape[0]
        prev, prev_ref = y[-1:], (yr[-1:] if yr is not None else None)
    out = {"mafd": mafd / n}
    if ref is not None:
        out["excess_flicker"] = excess / n
        top = sorted(range(len(per_frame)), key=lambda i: -per_frame[i])[:5]
        out["excess_peaks"] = [[i + 1, round(per_frame[i], 2)] for i in top]  # [frame t (vs t-1), value]
    return out


def hf_energy(frames: np.ndarray, batch: int = 16) -> float:
    k = torch.tensor([[0.0, 1.0, 0.0], [1.0, -4.0, 1.0], [0.0, 1.0, 0.0]]).view(1, 1, 3, 3)
    tot, n = 0.0, 0
    for s in range(0, len(frames), batch):
        y = _luma(frames[s : s + batch]).unsqueeze(1)
        tot += F.conv2d(y, k).abs().mean((1, 2, 3)).sum().item()
        n += y.shape[0]
    return tot / n


def roundtrip_psnr(frames: np.ndarray, src: np.ndarray, batch: int = 16) -> float:
    from torchvision.transforms import InterpolationMode
    from torchvision.transforms import functional as TVF

    mse, n = 0.0, 0
    for s in range(0, len(frames), batch):
        x = torch.from_numpy(frames[s : s + batch]).permute(0, 3, 1, 2).float()
        x = TVF.resize(x, list(src.shape[1:3]), interpolation=InterpolationMode.BICUBIC, antialias=True)
        r = torch.from_numpy(src[s : s + batch]).permute(0, 3, 1, 2).float()
        mse += (x.clamp(0, 255) - r).pow(2).mean((1, 2, 3)).sum().item()
        n += x.shape[0]
    return 10 * math.log10(255**2 / (mse / n))


def sheet(clips: dict[str, np.ndarray], frames: list[int], crops: list[tuple[int, int, int, int]], out: str):
    from PIL import Image, ImageDraw

    names = list(clips)
    pad, label_h = 8, 28
    cell_w = max(c[2] for c in crops)
    cell_h = max(c[3] for c in crops)
    rows = [(f, c) for f in frames for c in crops]
    W = len(names) * (cell_w + pad) + pad
    H = label_h + len(rows) * (cell_h + pad + label_h) + pad
    img = Image.new("RGB", (W, H), (24, 24, 24))
    draw = ImageDraw.Draw(img)
    for j, name in enumerate(names):
        draw.text((pad + j * (cell_w + pad) + 4, 6), name, fill=(240, 240, 240))
    y = label_h
    for f, (cx, cy, cw, ch) in rows:
        draw.text((pad + 4, y + 4), f"frame {f}, crop x{cx} y{cy} {cw}x{ch}", fill=(200, 200, 200))
        y += label_h
        for j, name in enumerate(names):
            crop = clips[name][f, cy : cy + ch, cx : cx + cw]
            img.paste(Image.fromarray(crop), (pad + j * (cell_w + pad), y))
        y += cell_h + pad
    img.save(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("source")
    ap.add_argument("bicubic")
    ap.add_argument("clips", nargs="+", help="NAME=PATH")
    ap.add_argument("--crops", default="", help='"x,y,w,h;..." in output pixels')
    ap.add_argument("--frames", default="24")
    ap.add_argument("--sheet")
    ap.add_argument("--json")
    ap.add_argument("--side-by-side", help="hstack bicubic | first clip, x264")
    args = ap.parse_args()

    src, _ = read_frames(args.source)
    bic, _ = read_frames(args.bicubic)
    clips = {"bicubic": bic}
    for item in args.clips:
        name, path = item.split("=", 1)
        clips[name] = read_frames(path)[0]
        if clips[name].shape != bic.shape:
            raise ValueError(f"{name}: shape {clips[name].shape} != bicubic {bic.shape}")
    result = {}
    for name, c in clips.items():
        r = temporal(c, None if name == "bicubic" else bic)
        r["hf_energy"] = hf_energy(c)
        r["roundtrip_psnr"] = roundtrip_psnr(c, src)
        result[name] = r
    for name in clips:
        result[name]["hf_ratio_vs_bicubic"] = result[name]["hf_energy"] / result["bicubic"]["hf_energy"]
    print(json.dumps(result, indent=1))
    if args.json:
        with open(args.json, "w") as f:
            json.dump(result, f, indent=1)
    if args.sheet and args.crops:
        crops = [tuple(int(v) for v in c.split(",")) for c in args.crops.split(";")]
        sheet(clips, [int(f) for f in args.frames.split(",")], crops, args.sheet)
    if args.side_by_side:
        first = args.clips[0].split("=", 1)[1]
        subprocess.check_call(["ffmpeg", "-v", "error", "-y", "-i", args.bicubic, "-i", first, "-filter_complex",
                               "[0:v][1:v]hstack=inputs=2[v]", "-map", "[v]", "-map", "1:a?", "-c:a", "copy",
                               "-c:v", "libx264", "-crf", "18", "-pix_fmt", "yuv420p", args.side_by_side])


if __name__ == "__main__":
    main()
