"""Compare two MiniMax-H3 clips of the same request and seed (e.g. every step vs Spectrum): per-frame PSNR (RGB),
SSIM (luma, 11x11 Gaussian) and LPIPS (AlexNet), how the gap evolves over the clip, temporal flicker, and the audio
tracks (waveform SNR, log-mel L1); optionally a contact sheet and a side-by-side MP4.

  python devtools/hpu/minimax_h3_video_compare.py REFERENCE.mp4 CANDIDATE.mp4 [--json OUT.json]
      [--sheet SHEET.png] [--side-by-side PAIR.mp4] [--mouth-box X0,Y0,X1,Y1] [--no-lpips]
      [--stills DIR --frames 0,40,96]

Both clips must have the same frame count and size (same request, seed and canvas). LPIPS needs the `lpips` package
(pure Python; on the Gaudi host it can live in a --target directory on PYTHONPATH) and torchvision's AlexNet weights
under $TORCH_HOME/hub/checkpoints; --no-lpips skips it. --mouth-box measures lip sync: for each clip, the lag (in
frames) that maximizes the correlation between the audio envelope and the motion inside the box.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import subprocess

import av
import numpy as np
import torch
import torch.nn.functional as F

AUDIO_RATE = 16000


def _frames(path: str) -> tuple[np.ndarray, float]:
    with av.open(path) as container:
        stream = container.streams.video[0]
        fps = float(stream.average_rate)
        return np.stack([f.to_ndarray(format="rgb24") for f in container.decode(video=0)]), fps


def _audio(path: str) -> np.ndarray | None:
    """Mono float32 at 16 kHz, or None when the clip has no audio stream."""
    with av.open(path) as container:
        if not container.streams.audio:
            return None
    raw = subprocess.check_output(["ffmpeg", "-v", "error", "-i", path, "-vn", "-ac", "1", "-ar", str(AUDIO_RATE),
                                   "-f", "f32le", "-"])
    return np.frombuffer(raw, np.float32).astype(np.float64)


def _ssim(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Per-frame SSIM of [N, 1, H, W] images in [0, 255]."""
    coords = torch.arange(11, dtype=torch.float64) - 5
    g = torch.exp(-(coords**2) / (2 * 1.5**2))
    g = (g / g.sum())[None, None]
    window = (g.transpose(-1, -2) @ g)[None].to(a.dtype)

    def blur(x):
        return F.conv2d(x, window)

    c1, c2 = (0.01 * 255) ** 2, (0.03 * 255) ** 2
    mu_a, mu_b = blur(a), blur(b)
    var_a = blur(a * a) - mu_a**2
    var_b = blur(b * b) - mu_b**2
    cov = blur(a * b) - mu_a * mu_b
    ssim = ((2 * mu_a * mu_b + c1) * (2 * cov + c2)) / ((mu_a**2 + mu_b**2 + c1) * (var_a + var_b + c2))
    return ssim.mean(dim=(1, 2, 3))


def _sharpness(luma: torch.Tensor) -> np.ndarray:
    """Per-frame mean |Laplacian| of [N, 1, H, W] luma in [0, 255]."""
    kernel = torch.tensor([[0, 1, 0], [1, -4, 1], [0, 1, 0]], dtype=luma.dtype)[None, None]
    return torch.cat([F.conv2d(luma[i : i + 8], kernel).abs().mean(dim=(1, 2, 3))
                      for i in range(0, len(luma), 8)]).numpy()


def _lpips(ref: np.ndarray, got: np.ndarray) -> np.ndarray:
    import lpips

    model = lpips.LPIPS(net="alex", verbose=False).eval()
    out = []
    with torch.no_grad():
        for i in range(0, len(ref), 8):
            a = torch.from_numpy(ref[i : i + 8]).permute(0, 3, 1, 2).float() / 127.5 - 1
            b = torch.from_numpy(got[i : i + 8]).permute(0, 3, 1, 2).float() / 127.5 - 1
            out.append(model(a, b).flatten())
    return torch.cat(out).numpy()


def _mel_filterbank(n_fft: int, n_mels: int, rate: int) -> torch.Tensor:
    """Slaney-style triangular mel filters, [n_mels, n_fft // 2 + 1] (HTK mel scale)."""

    def hz_to_mel(f):
        return 2595.0 * np.log10(1.0 + f / 700.0)

    def mel_to_hz(m):
        return 700.0 * (10 ** (m / 2595.0) - 1.0)

    freqs = np.linspace(0, rate / 2, n_fft // 2 + 1)
    edges = mel_to_hz(np.linspace(hz_to_mel(0.0), hz_to_mel(rate / 2), n_mels + 2))
    bank = np.zeros((n_mels, len(freqs)))
    for m in range(n_mels):
        lo, mid, hi = edges[m], edges[m + 1], edges[m + 2]
        bank[m] = np.clip(np.minimum((freqs - lo) / (mid - lo), (hi - freqs) / (hi - mid)), 0, None)
    return torch.from_numpy(bank)


def _log_mel(x: np.ndarray) -> torch.Tensor:
    n_fft, hop = 1024, 256
    spec = torch.stft(torch.from_numpy(x), n_fft, hop, window=torch.hann_window(n_fft, dtype=torch.float64),
                      return_complex=True).abs() ** 2
    return torch.log10(_mel_filterbank(n_fft, 80, AUDIO_RATE) @ spec + 1e-8)


def _audio_metrics(ra: np.ndarray, ga: np.ndarray) -> dict:
    n = min(len(ra), len(ga))
    ra, ga = ra[:n], ga[:n]
    snr = 10 * math.log10((ra**2).sum() / max(((ra - ga) ** 2).sum(), 1e-20))
    ma, mg = _log_mel(ra), _log_mel(ga)
    # log10 power: x10 is dB.
    l1_db = float((ma - mg).abs().mean()) * 10
    rms = lambda x: float(np.sqrt((x**2).mean()))  # noqa: E731
    return {"samples": n, "snr_db": snr, "log_mel_l1_db": l1_db, "rms_ref": rms(ra), "rms_got": rms(ga)}


def _sync_lag(frames: np.ndarray, audio: np.ndarray, fps: float, box: tuple[int, int, int, int]) -> dict:
    """Lag (frames; positive = motion after sound) maximizing corr(audio envelope, mouth-box motion)."""
    x0, y0, x1, y1 = box
    crop = frames[:, y0:y1, x0:x1].astype(np.float64).mean(axis=3)
    motion = np.abs(np.diff(crop, axis=0)).mean(axis=(1, 2))
    per_frame = AUDIO_RATE / fps
    env = np.array([np.sqrt((audio[int(i * per_frame) : int((i + 1) * per_frame)] ** 2).mean() + 1e-12)
                    for i in range(1, len(frames))])
    env = np.diff(np.concatenate([[env[0]], env]))  # onsets
    m = (motion - motion.mean()) / (motion.std() + 1e-12)
    e = (env - env.mean()) / (env.std() + 1e-12)
    best = max(range(-6, 7), key=lambda k: np.mean(m[max(k, 0) : len(m) + min(k, 0)] * e[max(-k, 0) : len(e) - max(k, 0)]))
    corr = float(np.mean(m[max(best, 0) : len(m) + min(best, 0)] * e[max(-best, 0) : len(e) - max(best, 0)]))
    return {"lag_frames": best, "corr": corr, "mouth_motion_mean": float(motion.mean())}


def _sheet(ref: np.ndarray, got: np.ndarray, path: str, labels: tuple[str, str]) -> list[int]:
    from PIL import Image, ImageDraw

    n = len(ref)
    picks = [round(p * (n - 1)) for p in (0, 0.25, 0.5, 0.75, 1.0)]
    h, w = ref.shape[1] // 2, ref.shape[2] // 2
    pad = 28
    sheet = Image.new("RGB", (3 * w, len(picks) * (h + pad)), "white")
    draw = ImageDraw.Draw(sheet)
    for row, index in enumerate(picks):
        diff = np.abs(ref[index].astype(np.int16) - got[index].astype(np.int16)).mean(axis=2)
        diff = np.clip(diff * 4, 0, 255).astype(np.uint8)
        tiles = [ref[index], got[index], np.stack([diff] * 3, axis=2)]
        y = row * (h + pad)
        for col, (tile, name) in enumerate(zip(tiles, (*labels, "|diff| x4"))):
            sheet.paste(Image.fromarray(tile).resize((w, h), Image.LANCZOS), (col * w, y + pad))
            draw.text((col * w + 6, y + 6), f"{name}  frame {index} ({100 * index // (n - 1)}%)", fill="black")
    sheet.save(path)
    return picks


def _side_by_side(reference: str, candidate: str, out: str, labels: tuple[str, str]) -> None:
    text = "drawtext=text='{}':x=12:y=12:fontsize=28:fontcolor=white:box=1:boxcolor=black@0.5"
    graph = (f"[0:v]{text.format(labels[0])}[a];[1:v]{text.format(labels[1])}[b];[a][b]hstack=inputs=2[v]")
    subprocess.check_call(["ffmpeg", "-v", "error", "-y", "-i", reference, "-i", candidate, "-filter_complex", graph,
                           "-map", "[v]", "-map", "0:a?", "-c:v", "libx264", "-crf", "18", "-preset", "medium",
                           "-pix_fmt", "yuv420p", "-c:a", "copy", out])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("reference")
    parser.add_argument("candidate")
    parser.add_argument("--labels", default="exact,spectrum", help="names of the two clips for the sheet / MP4")
    parser.add_argument("--json", help="write every number (per-frame series included) here")
    parser.add_argument("--sheet", help="contact sheet PNG: frames at 0/25/50/75/100%%, reference | candidate | diff")
    parser.add_argument("--side-by-side", help="MP4 of the two clips side by side (reference audio)")
    parser.add_argument("--mouth-box", help="X0,Y0,X1,Y1 pixel box around the mouth: audio/motion sync lag")
    parser.add_argument("--no-lpips", action="store_true")
    parser.add_argument("--stills", help="directory for reference|candidate side-by-side PNGs")
    parser.add_argument("--frames", default="0", help="frame indices for --stills")
    args = parser.parse_args()
    labels = tuple(args.labels.split(","))

    (ref, fps), (got, _) = _frames(args.reference), _frames(args.candidate)
    if ref.shape != got.shape:
        raise SystemExit(f"clips differ in shape: {ref.shape} vs {got.shape}")
    a = torch.from_numpy(ref).double()
    b = torch.from_numpy(got).double()
    mse = ((a - b) ** 2).mean(dim=(1, 2, 3))
    psnr = (10 * torch.log10(255.0**2 / mse.clamp_min(1e-10))).numpy()
    weights = torch.tensor([0.299, 0.587, 0.114], dtype=torch.float64)
    luma_a = (a @ weights)[:, None]
    luma_b = (b @ weights)[:, None]
    ssim = torch.cat([_ssim(luma_a[i : i + 8], luma_b[i : i + 8]) for i in range(0, len(luma_a), 8)]).numpy()
    lp = None if args.no_lpips else _lpips(ref, got)
    del a, b, mse

    n = len(ref)
    result = {"frames": n, "width": ref.shape[2], "height": ref.shape[1], "fps": fps,
              "psnr_mean": float(psnr.mean()), "psnr_min": float(psnr.min()), "psnr_min_frame": int(psnr.argmin()),
              "ssim_mean": float(ssim.mean()), "ssim_min": float(ssim.min()), "ssim_min_frame": int(ssim.argmin())}
    print(f"{n} frames {ref.shape[2]}x{ref.shape[1]}: PSNR mean {psnr.mean():.2f} dB, min {psnr.min():.2f} "
          f"(frame {int(psnr.argmin())}); SSIM mean {ssim.mean():.4f}, min {ssim.min():.4f} (frame {int(ssim.argmin())})")
    if lp is not None:
        result.update(lpips_mean=float(lp.mean()), lpips_max=float(lp.max()), lpips_max_frame=int(lp.argmax()))
        print(f"LPIPS (alex) mean {lp.mean():.4f}, max {lp.max():.4f} (frame {int(lp.argmax())})")

    # The gap over the clip: five equal segments, first to last.
    segments = []
    for k in range(5):
        lo, hi = k * n // 5, (k + 1) * n // 5
        seg = {"frames": [lo, hi - 1], "psnr": float(psnr[lo:hi].mean()), "ssim": float(ssim[lo:hi].mean())}
        if lp is not None:
            seg["lpips"] = float(lp[lo:hi].mean())
        segments.append(seg)
    result["segments"] = segments
    print("by fifth of the clip: " + "; ".join(
        f"{s['frames'][0]}-{s['frames'][1]} {s['psnr']:.2f} dB / {s['ssim']:.4f}"
        + (f" / {s['lpips']:.4f}" if "lpips" in s else "") for s in segments))

    # Flicker: mean |frame t - frame t-1| of each clip (0-255), and how far the candidate's frame-to-frame change is
    # from the reference's.
    d_ref = np.abs(np.diff(ref.astype(np.int16), axis=0)).mean(axis=(1, 2, 3))
    d_got = np.abs(np.diff(got.astype(np.int16), axis=0)).mean(axis=(1, 2, 3))
    result.update(flicker_ref=float(d_ref.mean()), flicker_got=float(d_got.mean()),
                  flicker_ratio=float(d_got.mean() / max(d_ref.mean(), 1e-12)),
                  flicker_p95_ref=float(np.percentile(d_ref, 95)), flicker_p95_got=float(np.percentile(d_got, 95)))
    print(f"frame-to-frame mean abs diff: {labels[0]} {d_ref.mean():.3f}, {labels[1]} {d_got.mean():.3f} "
          f"(ratio {result['flicker_ratio']:.3f}); p95 {result['flicker_p95_ref']:.3f} / {result['flicker_p95_got']:.3f}")

    # Detail that does not need alignment: mean |Laplacian| of luma; a blurrier clip scores lower.
    s_ref, s_got = _sharpness(luma_a), _sharpness(luma_b)
    result.update(sharpness_ref=float(s_ref.mean()), sharpness_got=float(s_got.mean()),
                  sharpness_ratio=float(s_got.mean() / max(s_ref.mean(), 1e-12)),
                  sharpness_by_fifth=[[float(s_ref[k * n // 5 : (k + 1) * n // 5].mean()),
                                       float(s_got[k * n // 5 : (k + 1) * n // 5].mean())] for k in range(5)])
    print(f"sharpness (mean |Laplacian|): {labels[0]} {s_ref.mean():.3f}, {labels[1]} {s_got.mean():.3f} "
          f"(ratio {result['sharpness_ratio']:.3f})")
    del luma_a, luma_b

    ra, ga = _audio(args.reference), _audio(args.candidate)
    if ra is not None and ga is not None:
        result["audio"] = _audio_metrics(ra, ga)
        au = result["audio"]
        print(f"audio: SNR {au['snr_db']:.2f} dB, log-mel L1 {au['log_mel_l1_db']:.2f} dB over {au['samples']} "
              f"samples; RMS {au['rms_ref']:.4f} / {au['rms_got']:.4f}")
        if args.mouth_box:
            box = tuple(int(v) for v in args.mouth_box.split(","))
            result["sync"] = {labels[0]: _sync_lag(ref, ra, fps, box), labels[1]: _sync_lag(got, ga, fps, box)}
            for name, s in result["sync"].items():
                print(f"lip sync {name}: lag {s['lag_frames']} frames, corr {s['corr']:.3f}, "
                      f"mouth motion {s['mouth_motion_mean']:.3f}")

    if args.sheet:
        result["sheet_frames"] = _sheet(ref, got, args.sheet, labels)
    if args.side_by_side:
        _side_by_side(args.reference, args.candidate, args.side_by_side, labels)
    if args.stills:
        from PIL import Image

        os.makedirs(args.stills, exist_ok=True)
        for index in (int(i) for i in args.frames.split(",")):
            Image.fromarray(np.concatenate([ref[index], got[index]], axis=1)).save(
                os.path.join(args.stills, f"frame{index:03d}.png"))
    if args.json:
        result["series"] = {"psnr": psnr.tolist(), "ssim": ssim.tolist(), "lpips": None if lp is None else lp.tolist(),
                            "diff_ref": d_ref.tolist(), "diff_got": d_got.tolist(),
                            "sharpness_ref": s_ref.tolist(), "sharpness_got": s_got.tolist()}
        with open(args.json, "w") as f:
            json.dump(result, f, indent=1)


if __name__ == "__main__":
    main()
