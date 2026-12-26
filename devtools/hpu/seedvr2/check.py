"""SeedVR2 on Gaudi vs CPU: catch silent HPU miscompiles (Gaudi eager has returned wrong high-rank permutes).

  # CPU runs (no card): FP32 reference, then the BF16 floor with the HPU's precision policy
  python devtools/hpu/seedvr2/check.py run --device cpu --precision fp32 --official --out REF.pt IN.mp4
  python devtools/hpu/seedvr2/check.py run --device cpu --precision bf16 --ref REF.pt --out FLOOR.pt IN.mp4
  # on a card
  HABANA_VISIBLE_MODULES=2 python devtools/hpu/seedvr2/check.py run --device hpu --ref REF.pt --out HPU.pt IN.mp4
  python devtools/hpu/seedvr2/check.py compare REF.pt FLOOR.pt HPU.pt

Input: the first --frames frames of IN.mp4, centre crop --crop HxW, bicubic x1.40625 (768 -> 1080 scale), padded
to /16. Stages compared with identical inputs (each run takes the reference's encoder mean and DiT output as the
next stage's input): VAE encoder mean, DiT output latent, VAE decode pixels, and the end-to-end chain of each run.
`run --layouts-only` checks the rank <= 4 layout replacements against einops on the device.
"""

from __future__ import annotations

import argparse
import math
import os
import sys

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)


def _input(path: str, frames: int, crop: tuple[int, int]) -> torch.Tensor:
    from upscale import bicubic, pad16, read_frames

    f, _ = read_frames(path)
    f = f[:frames]
    h, w = f.shape[1:3]
    y0, x0 = (h - crop[0]) // 2, (w - crop[1]) // 2
    f = f[:, y0 : y0 + crop[0], x0 : x0 + crop[1]]
    size = (round(crop[0] * 1080 / 768), round(crop[1] * 1080 / 768))
    x, _ = pad16(bicubic(f, size) * 2 - 1)
    return x.permute(1, 0, 2, 3).contiguous()  # c t h w


def _layouts(device: str) -> dict:
    import einops
    import seedvr2_hpu as s

    torch.manual_seed(0)
    res = {}
    lin = torch.nn.Linear(64, 16 * 4).to(device)
    x = lin(torch.randn(9 * 34 * 60, 64, device=device)).reshape(9, 34, 60, 64)  # a reshaped GEMM output
    want = einops.rearrange(x.cpu(), "T (H h) (W w) c -> T H W (h w c)", h=2, w=2)
    res["patchify"] = (s.patchify(x, 2, 2).cpu() - want).abs().max().item()
    want = einops.rearrange(x.cpu(), "T H W (h w c) -> T (H h) (W w) c", h=2, w=2)
    res["unpatchify"] = (s.unpatchify(x, 2, 2).cpu() - want).abs().max().item()
    conv = torch.nn.Conv3d(8, 8 * 8, 1).to(device)
    y = conv(torch.randn(1, 8, 3, 17, 30, device=device))
    want = einops.rearrange(y.cpu(), "b (x y z c) f h w -> b c (f z) (h x) (w y)", x=2, y=2, z=2)
    res["upsample_shuffle"] = (s.upsample_shuffle(y, 2, 2, 2).cpu() - want).abs().max().item()
    q, k, v = (torch.randn(3 * 50 + 2 * 31, 4, 32, device=device, dtype=torch.bfloat16) for _ in range(3))
    cu = torch.tensor([0, 50, 81, 131, 162, 212], dtype=torch.int32, device=device)
    got = s.varlen_attention(q, k, v, cu, cu).float().cpu()
    ref = []
    cuc = cu.tolist()
    for a, b in zip(cuc[:-1], cuc[1:]):
        qq, kk, vv = (t[a:b].float().cpu().transpose(0, 1) for t in (q, k, v))
        ref.append(torch.nn.functional.scaled_dot_product_attention(qq, kk, vv).transpose(0, 1))
    res["varlen_attention"] = (got - torch.cat(ref)).abs().max().item()
    return res


def run(args):
    import seedvr2_hpu as s

    s.setup(args.device, replace_layouts=not args.official)
    out = {"layouts": _layouts(args.device)}
    print("layouts max abs err:", out["layouts"], flush=True)
    if args.layouts_only:
        return
    prec = (s.Precision(dit_weights=torch.float32, autocast=None, vae=torch.float32) if args.precision == "fp32"
            else s.Precision())
    model = s.Upscaler(device=args.device, precision=prec, vae_split=args.vae_split,
                       vae_conv_max_mem=args.vae_conv_max_mem, model=args.model)
    ref = torch.load(args.ref) if args.ref else None
    dev = model.device
    if args.dit_blocks:
        return _dit_blocks(model, ref, prec, args.out)
    video = _input(args.input, args.frames, tuple(int(v) for v in args.crop.split("x")))
    with torch.no_grad():
        vae = model.runner.vae
        vdt = prec.vae
        mean = vae.encode(video.unsqueeze(0).to(dev, vdt)).posterior.mode().squeeze(0)
        scale = model.runner.config.vae.scaling_factor
        latent = (mean.permute(1, 2, 3, 0) * scale).float().cpu()  # t h w c, as vae_encode
        out["encode"] = latent
        lat_in = ref["encode"] if ref else latent
        noise = torch.randn(lat_in.shape, generator=torch.Generator().manual_seed(1))
        out["noise"] = noise
        dit = model.dit(lat_in.to(dev, vdt), noise=(ref["noise"] if ref else noise).to(dev, vdt)).float().cpu()
        out["dit"] = dit
        dec_in = ref["dit"] if ref else dit
        out["decode"] = model.decode(dec_in.to(dev, vdt)).float().cpu()
        out["e2e"] = model.decode(model.dit(latent.to(dev, vdt), noise=noise.to(dev, vdt))).float().cpu()
    torch.save(out, args.out)
    print("saved", args.out, {k: tuple(v.shape) for k, v in out.items() if torch.is_tensor(v)})


def _dit_blocks(model, ref, prec, out_path):
    """DiT only, on the reference's latent and noise; dump every block's video output (localises a divergence)."""
    dumps = {}
    dit = model.runner.dit

    def hook(name):
        def fn(_mod, _inp, out):
            dumps[name] = (out[0] if isinstance(out, tuple) else out).float().cpu()
        return fn

    dit.vid_in.register_forward_hook(hook("vid_in"))
    for i, blk in enumerate(dit.blocks):
        blk.register_forward_hook(hook(f"block{i:02d}"))
    dumps["dit"] = model.dit(ref["encode"].to(model.device, prec.vae), noise=ref["noise"].to(model.device, prec.vae))
    dumps["dit"] = dumps["dit"].float().cpu()
    torch.save(dumps, out_path)
    print("saved", out_path, len(dumps))


def compare_blocks(args):
    a, b = torch.load(args.files[0]), torch.load(args.files[1])
    for k in a:
        if torch.is_tensor(a[k]) and k in b:
            x, y = a[k].flatten().double(), b[k].flatten().double()
            cos = torch.nn.functional.cosine_similarity(x, y, dim=0).item()
            print(f"{k:8s} cos {cos:.6f} rel-L2 {((x - y).norm() / x.norm()).item():.5f}")


def _psnr(a: torch.Tensor, b: torch.Tensor, peak: float) -> float:
    mse = (a.float() - b.float()).pow(2).mean().item()
    return float("inf") if mse == 0 else 10 * math.log10(peak**2 / mse)


def compare(args):
    ref = torch.load(args.files[0])
    print("layouts (ref run):", ref["layouts"])
    for path in args.files[1:]:
        c = torch.load(path)
        print(f"== {os.path.basename(path)} layouts {c['layouts']}")
        for k in ("encode", "dit", "decode", "e2e"):
            a, b = ref[k], c[k]
            cos = torch.nn.functional.cosine_similarity(a.flatten().double(), b.flatten().double(), dim=0).item()
            rel = ((a - b).norm() / a.norm()).item()
            if k in ("decode", "e2e"):
                extra = f"PSNR {_psnr(a.clamp(-1, 1), b.clamp(-1, 1), 2.0):.2f} dB (pixels in [-1, 1])"
            else:
                extra = f"max abs {(a - b).abs().max().item():.4f}"
            print(f"  {k:7s} cos {cos:.6f} rel-L2 {rel:.5f} {extra}")


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("input")
    r.add_argument("--device", default="hpu")
    r.add_argument("--model", choices=["3b", "7b"], default="3b")
    r.add_argument("--precision", choices=["fp32", "bf16"], default="bf16")
    r.add_argument("--frames", type=int, default=17)
    r.add_argument("--crop", default="320x576")
    r.add_argument("--vae-split", type=int, default=4)
    r.add_argument("--vae-conv-max-mem", type=float, default=math.inf,
                   help="GiB; e.g. 0.02 forces the official spatial conv splitting on the small crop")
    r.add_argument("--ref")
    r.add_argument("--out")
    r.add_argument("--layouts-only", action="store_true")
    r.add_argument("--dit-blocks", action="store_true", help="DiT only on --ref inputs, dump per-block outputs")
    r.add_argument("--official", action="store_true", help="official einops layouts and AdaSingle (CPU reference)")
    c = sub.add_parser("compare")
    c.add_argument("files", nargs="+")
    c.add_argument("--blocks", action="store_true", help="compare two --dit-blocks dumps")
    args = ap.parse_args()
    if args.cmd == "run":
        if args.device == "hpu" and os.environ.get("HABANA_VISIBLE_MODULES", "") in ("", "0", "1"):
            raise SystemExit("set HABANA_VISIBLE_MODULES to one of the H3 modules (2-7)")
        run(args)
    elif args.blocks:
        compare_blocks(args)
    else:
        compare(args)


if __name__ == "__main__":
    main()
