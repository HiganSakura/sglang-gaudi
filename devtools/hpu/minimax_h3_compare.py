"""Compare two MiniMax-H3 clips of the same seed and prompt: per-frame PSNR (RGB) and SSIM (luma, 11x11 Gaussian),
mean and min over frames, and each clip's audio stream count and RMS.

  python devtools/hpu/minimax_h3_compare.py REFERENCE.mp4 TEST.mp4

Decodes with ffmpeg/ffprobe. Same-seed whole-clip PSNR is harsh on a diffusion trajectory: TP2 vs TP6 of the same
model differ by ~22 dB after 50 steps but ~41 dB after one forward, so compare against a known rounding floor.
"""

import json
import subprocess
import sys

import numpy as np
import torch
import torch.nn.functional as F


def _frames(path: str) -> tuple[np.ndarray, int]:
    info = json.loads(subprocess.check_output(["ffprobe", "-v", "error", "-show_streams", "-of", "json", path]))
    video = next(s for s in info["streams"] if s["codec_type"] == "video")
    audio_streams = sum(s["codec_type"] == "audio" for s in info["streams"])
    width, height = int(video["width"]), int(video["height"])
    raw = subprocess.check_output(["ffmpeg", "-v", "error", "-i", path, "-f", "rawvideo", "-pix_fmt", "rgb24", "-"])
    return np.frombuffer(raw, np.uint8).reshape(-1, height, width, 3), audio_streams


def _audio_rms(path: str) -> float:
    raw = subprocess.check_output(["ffmpeg", "-v", "error", "-i", path, "-vn", "-f", "f32le", "-ac", "1", "-ar", "16000", "-"])
    samples = np.frombuffer(raw, np.float32)
    return float(np.sqrt((samples**2).mean())) if samples.size else 0.0


def _ssim(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    g = torch.exp(-((torch.arange(11) - 5.0) ** 2) / (2 * 1.5**2))
    g = g / g.sum()
    kernel = (g[:, None] * g[None, :])[None, None]
    blur = lambda x: F.conv2d(x, kernel)  # noqa: E731
    c1, c2 = (0.01 * 255) ** 2, (0.03 * 255) ** 2
    ma, mb = blur(a), blur(b)
    va, vb, cov = blur(a * a) - ma**2, blur(b * b) - mb**2, blur(a * b) - ma * mb
    s = ((2 * ma * mb + c1) * (2 * cov + c2)) / ((ma**2 + mb**2 + c1) * (va + vb + c2))
    return s.mean(dim=(1, 2, 3))


def main() -> None:
    reference, test = sys.argv[1], sys.argv[2]
    ref, ref_audio = _frames(reference)
    out, out_audio = _frames(test)
    n = min(len(ref), len(out))
    r = torch.from_numpy(ref[:n].astype(np.float32))
    t = torch.from_numpy(out[:n].astype(np.float32))
    mse = ((r - t) ** 2).mean(dim=(1, 2, 3))
    psnr = 10 * torch.log10(255**2 / mse.clamp_min(1e-10))
    weights = torch.tensor([0.299, 0.587, 0.114])
    luma = lambda x: (x * weights).sum(-1)[:, None]  # noqa: E731
    ssim = torch.cat([_ssim(luma(r[i : i + 16]), luma(t[i : i + 16])) for i in range(0, n, 16)])
    print(
        f"frames {len(ref)}/{len(out)}  PSNR mean {psnr.mean():.2f} min {psnr.min():.2f} dB  "
        f"SSIM mean {ssim.mean():.4f} min {ssim.min():.4f}  "
        f"audio streams {ref_audio}/{out_audio} rms {_audio_rms(reference):.4f}/{_audio_rms(test):.4f}"
    )


if __name__ == "__main__":
    main()
