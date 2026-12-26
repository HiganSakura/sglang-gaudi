"""Tiled vs whole-frame VAE decode of the same latent (CPU by default: needs the weights, no card).

  python devtools/hpu/seedvr2/check_tiles.py --latent /data/seedvr2/check7b/cpu.pt            # a check.py dump
  python devtools/hpu/seedvr2/check_tiles.py --video IN.mp4 --crop 464x1024 --frames 13          # VAE-encoded frames
  python devtools/hpu/seedvr2/check_tiles.py --video IN.mp4 --crop 576x1344 --size 1440x3360     # the 21:9 2k plan
  python devtools/hpu/seedvr2/check_tiles.py --video IN.mp4 --crop 464x832 --axis hw --max-tile 64  # a 2-D grid
      [--axis w|h|hw] [--max-tile 64] [--overlap 32] [--margin 8] [--precision fp32|bf16] [--save OUT.pt]

Prints, for pixels in [-1, 1]: PSNR and max abs difference of tiled against whole over the frame, over the pixels one
tile alone supplies (weight 1) and over the cross-fades, and a seam score per cross-fade boundary: the difference's
column-to-column step there (relative to the picture's) over the median of all columns (about 1 = the boundary does
not stand out), along each cut axis. Exits 1 when --min-psnr or --max-seam is not met. The two decodes are not the same function (group
norms and the mid-block attention see one tile): measured on CPU FP32, 51-54 dB and seams 1.0-1.2 with 640-pixel
tiles, 53 dB and 1.04 on a 21:9 frame at half the 2k size (--size 720x1680 --max-tile 121 --frames 9). plan.py picks tiles of 320 latent cells; --max-tile scales that down to the
test latent.
"""

from __future__ import annotations

import argparse
import math
import os
import sys

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import plan  # noqa: E402


def _psnr(a: torch.Tensor, b: torch.Tensor) -> float:
    mse = (a - b).pow(2).mean().item()
    return float("inf") if mse == 0 else 10 * math.log10(4.0 / mse)


def _solo(spans, margin, n: int) -> torch.Tensor:
    """Pixels along one axis that a single tile supplies (weight 1)."""
    solo = torch.zeros(n, dtype=torch.bool)
    for (s, _), w in zip(spans, plan.tile_weights(spans, margin)):
        w = torch.tensor(w)
        solo[s * plan.VAE_SCALE : s * plan.VAE_SCALE + len(w)] |= w == 1.0
    return solo


def _seams(whole: torch.Tensor, diff: torch.Tensor, solo: torch.Tensor) -> list[float]:
    """Along the last axis: the difference's column-to-column step over that of the picture, at each fade boundary,
    over its median (a seam is a boundary where it stands out from the other columns)."""
    step = (diff[..., 1:] - diff[..., :-1]).abs().mean((0, 1, 2))
    ratio = step / (whole[..., 1:] - whole[..., :-1]).abs().mean((0, 1, 2)).clamp_min(1e-6)
    edges = (solo[1:] != solo[:-1]).nonzero().flatten()
    return (ratio[edges] / ratio.median()).tolist()


def compare(whole: torch.Tensor, tiled: torch.Tensor, tiling: plan.DecodeTiling) -> dict:
    """whole, tiled [c, t, H, W] of a tiling.h x tiling.w grid."""
    whole, tiled = whole.float().clamp(-1, 1), tiled.float().clamp(-1, 1)
    solo_h = _solo(tiling.h, tiling.margin, whole.shape[2])
    solo_w = _solo(tiling.w, tiling.margin, whole.shape[3])
    solo = solo_h.view(-1, 1) & solo_w.view(1, -1)
    diff = tiled - whole
    seams = []
    if len(tiling.w) > 1:
        seams += _seams(whole, diff, solo_w)
    if len(tiling.h) > 1:
        seams += _seams(whole.transpose(2, 3), diff.transpose(2, 3), solo_h)
    return {"psnr_all": _psnr(tiled, whole), "psnr_solo": _psnr(tiled[..., solo], whole[..., solo]),
            "psnr_fade": _psnr(tiled[..., ~solo], whole[..., ~solo]), "max_abs": diff.abs().max().item(),
            "mean_abs": diff.abs().mean().item(), "over_0.1": (diff.abs() > 0.1).float().mean().item(),
            "mean_shift_solo": diff[..., solo].mean().item(), "seam": max(seams, default=0.0), "seams": seams}


def _latent(args, model, dtype) -> torch.Tensor:
    if args.latent:
        return torch.load(args.latent)["dit"]
    from upscale import bicubic, pad16, read_frames

    h, w = (int(v) for v in args.crop.split("x"))
    f, _ = read_frames(args.video)
    f = f[: args.frames]
    y0, x0 = (f.shape[1] - h) // 2, (f.shape[2] - w) // 2
    f = f[:, y0 : y0 + h, x0 : x0 + w]
    if args.size:
        x = bicubic(f, tuple(int(v) for v in args.size.split("x"))) * 2 - 1
    else:
        x = torch.from_numpy(f.copy()).permute(0, 3, 1, 2).float() / 127.5 - 1
    x, _ = pad16(x)
    return model.encode(x.permute(1, 0, 2, 3).contiguous().to(dtype))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--latent", help="check.py dump: its DiT output latent is decoded")
    ap.add_argument("--video")
    ap.add_argument("--crop", default="464x1024", help="HxW centre crop of --video, decoded at that size")
    ap.add_argument("--size", help="HxW: bicubic-resize the crop to this first (the server's input to the VAE)")
    ap.add_argument("--frames", type=int, default=5)
    ap.add_argument("--axis", choices=["w", "h", "hw"], default="w", help="the latent axes cut into tiles")
    ap.add_argument("--max-tile", type=int, default=plan.DECODE_TILE_MAX)
    ap.add_argument("--overlap", type=int, default=plan.DECODE_TILE_OVERLAP)
    ap.add_argument("--margin", type=int, default=plan.DECODE_TILE_MARGIN)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--precision", choices=["fp32", "bf16"], default="fp32")
    ap.add_argument("--min-psnr", type=float, default=48.0, help="required PSNR (dB) over the whole frame")
    ap.add_argument("--max-seam", type=float, default=1.5)
    ap.add_argument("--save", help="write {whole, tiled} here")
    args = ap.parse_args()
    if bool(args.latent) == bool(args.video):
        raise SystemExit("give --latent or --video")

    import seedvr2_hpu as s

    s.setup(args.device)
    dtype = torch.float32 if args.precision == "fp32" else torch.bfloat16
    prec = s.Precision(dit_weights=torch.float32, autocast=None, vae=dtype)
    model = s.Upscaler(device=args.device, precision=prec, model="3b")  # the two sizes share the VAE
    with torch.no_grad():
        latent = _latent(args, model, dtype).to(model.device, dtype)
        def spans(axis: str, length: int):
            return plan.tile_spans(length, args.max_tile, args.overlap) if axis in args.axis else ((0, length),)

        tiling = plan.DecodeTiling(h=spans("h", latent.shape[1]), w=spans("w", latent.shape[2]), margin=args.margin)
        print("latent", tuple(latent.shape), "tiles", tiling, flush=True)
        whole = model.decode(latent).float().cpu()
        tiled = model.decode(latent, tiling=tiling)
    res = compare(whole, tiled, tiling)
    print({k: (round(v, 5) if isinstance(v, float) else [round(x, 5) for x in v]) for k, v in res.items()})
    if args.save:
        torch.save({"whole": whole, "tiled": tiled, "h": tiling.h, "w": tiling.w}, args.save)
    if res["psnr_all"] < args.min_psnr or res["seam"] > args.max_seam:
        raise SystemExit(f"tiled decode differs: PSNR {res['psnr_all']:.2f} dB, seam {res['seam']:.4f}")


if __name__ == "__main__":
    main()
