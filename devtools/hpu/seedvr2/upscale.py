"""Upscale an H3 clip with SeedVR2 (3B, or the 7B with --model 7b) on Gaudi: 1344x768 -> 1890x1080 (aspect kept), audio stream-copied.

  python devtools/hpu/seedvr2/upscale.py IN.mp4 OUT.mp4 [--height 1080] [--color wavelet|lab|none]
      [--chunk 0 | --chunk 45 --overlap 8] [--modules 2,3,4,5] [--vae-split 4] [--json T.json] [--bicubic B.mp4]

Pipeline: decode -> bicubic resize to the target (SeedVR2's own input) -> reflect-pad to a multiple of 16 ->
VAE encode -> one DiT step -> VAE decode -> crop -> colour fix against the bicubic frames -> x264 + copied audio.
--chunk 0 runs the whole clip as one 4n+1-frame batch (the official script); --chunk N runs overlapping temporal
batches of N frames blended linearly over --overlap frames. --modules with several module ids splits the clip into
that many overlapping chunks, one worker process per card (temporal parallelism; each worker loads the model).
The output must have the input's frame count and container duration, else the run fails.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from plan import decode_tiling, plan_chunks  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
WORK = os.environ.get("SEEDVR2_WORK", "/data/seedvr2/work")
# Modules serving production (Qwen 0, H3 images 1, H3 TP4 2-5; memory card-allocation): never touched by this tool.
PRODUCTION_MODULES = {"0", "1", "2", "3", "4", "5"}


# ----------------------------------------------------------------------------------------------------------------
# Video I/O.
# ----------------------------------------------------------------------------------------------------------------
def probe(path: str) -> dict:
    out = subprocess.check_output(["ffprobe", "-v", "error", "-show_entries",
                                   "format=duration:stream=codec_type,width,height,nb_frames,r_frame_rate,duration",
                                   "-of", "json", path])
    return json.loads(out)


def read_frames(path: str) -> tuple[np.ndarray, str]:
    info = probe(path)
    v = next(s for s in info["streams"] if s["codec_type"] == "video")
    w, h = int(v["width"]), int(v["height"])
    raw = subprocess.check_output(["ffmpeg", "-v", "error", "-i", path, "-f", "rawvideo", "-pix_fmt", "rgb24", "-"])
    frames = np.frombuffer(raw, np.uint8).reshape(-1, h, w, 3)
    return frames, v["r_frame_rate"]


def write_video(frames: np.ndarray, fps: str, out: str, audio_from: str | None, crf: int = 16) -> None:
    t, h, w, _ = frames.shape
    cmd = ["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{w}x{h}", "-r", fps,
           "-i", "-"]
    if audio_from:
        cmd += ["-i", audio_from, "-map", "0:v", "-map", "1:a?", "-c:a", "copy"]  # "?": inputs without audio
    cmd += ["-c:v", "libx264", "-preset", "medium", "-crf", str(crf), "-pix_fmt", "yuv420p", "-movflags", "+faststart",
            out]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    proc.stdin.write(np.ascontiguousarray(frames).tobytes())
    proc.stdin.close()
    if proc.wait() != 0:
        raise RuntimeError(f"ffmpeg failed for {out}")


def check_duration(src: str, out: str) -> dict:
    a, b = probe(src), probe(out)
    fa, fb = float(a["format"]["duration"]), float(b["format"]["duration"])
    va = next(s for s in a["streams"] if s["codec_type"] == "video")
    vb = next(s for s in b["streams"] if s["codec_type"] == "video")
    res = {"in_duration": fa, "out_duration": fb, "in_frames": int(va["nb_frames"]), "out_frames": int(vb["nb_frames"])}
    if res["in_frames"] != res["out_frames"] or abs(fa - fb) > 1e-3:
        raise RuntimeError(f"duration mismatch: {res}")
    return res


# ----------------------------------------------------------------------------------------------------------------
# Pre/post-processing (CPU).
# ----------------------------------------------------------------------------------------------------------------
def target_size(h: int, w: int, out_h: int) -> tuple[int, int]:
    out_w = round(w * out_h / h)
    return out_h, out_w + (out_w % 2)  # x264 4:2:0 needs even sizes


def bicubic(frames: np.ndarray, size: tuple[int, int], batch: int = 16) -> torch.Tensor:
    """uint8 [t, h, w, 3] -> float [t, 3, H, W] in [0, 1], torchvision bicubic + antialias (SeedVR2's NaResize)."""
    from torchvision.transforms import functional as TVF
    from torchvision.transforms import InterpolationMode

    outs = []
    for s in range(0, len(frames), batch):
        x = torch.from_numpy(frames[s : s + batch]).permute(0, 3, 1, 2).float() / 255.0
        outs.append(TVF.resize(x, list(size), interpolation=InterpolationMode.BICUBIC, antialias=True).clamp(0, 1))
    return torch.cat(outs)


def pad16(x: torch.Tensor) -> tuple[torch.Tensor, tuple[int, int]]:
    """[t, 3, H, W] -> reflect-padded to multiples of 16 (bottom/right), plus the original (H, W)."""
    h, w = x.shape[-2:]
    ph, pw = (-h) % 16, (-w) % 16
    return (F.pad(x, (0, pw, 0, ph), mode="reflect") if ph or pw else x), (h, w)


def pad_4n1(x: torch.Tensor) -> torch.Tensor:
    """[t, ...] -> repeat the last frame up to 4n+1 frames (the official cut_videos)."""
    t = x.shape[0]
    need = (-(t - 1)) % 4
    return torch.cat([x, x[-1:].expand(need, *x.shape[1:])]) if need else x


def to_uint8(x: torch.Tensor) -> np.ndarray:
    """[t, 3, H, W] in [-1, 1] -> uint8 [t, H, W, 3]."""
    x = x.clamp(-1, 1).add(1).mul(127.5).round().to(torch.uint8)
    return x.permute(0, 2, 3, 1).contiguous().numpy()


# ----------------------------------------------------------------------------------------------------------------
# Colour correction against the bicubic upscale.
# ----------------------------------------------------------------------------------------------------------------
def _wavelet_blur(x: torch.Tensor, radius: int) -> torch.Tensor:
    k = torch.tensor([[1 / 16, 1 / 8, 1 / 16], [1 / 8, 1 / 4, 1 / 8], [1 / 16, 1 / 8, 1 / 16]], dtype=x.dtype,
                     device=x.device)
    k = k.expand(x.shape[1], 1, 3, 3)
    x = F.pad(x, (radius,) * 4, mode="replicate")
    return F.conv2d(x, k, groups=x.shape[1], dilation=radius)


def _wavelet_split(x: torch.Tensor, levels: int = 5) -> tuple[torch.Tensor, torch.Tensor]:
    high = torch.zeros_like(x)
    for i in range(levels):
        low = _wavelet_blur(x, 2**i)
        high += x - low
        x = low
    return high, x


def wavelet_fix(sr: torch.Tensor, ref: torch.Tensor) -> torch.Tensor:
    """High frequencies from SeedVR2, low frequencies (colour, tone) from the reference (StableSR / SeedVR demo)."""
    return _wavelet_split(sr)[0] + _wavelet_split(ref)[1]


def _srgb_to_lab(x: torch.Tensor) -> torch.Tensor:
    x = x.clamp(0, 1)
    lin = torch.where(x > 0.04045, ((x + 0.055) / 1.055) ** 2.4, x / 12.92)
    m = torch.tensor([[0.4124564, 0.3575761, 0.1804375], [0.2126729, 0.7151522, 0.0721750],
                      [0.0193339, 0.1191920, 0.9503041]], dtype=x.dtype, device=x.device)
    white = torch.tensor([0.95047, 1.0, 1.08883], dtype=x.dtype, device=x.device).view(1, 3, 1, 1)
    xyz = torch.einsum("ij,tjhw->tihw", m, lin) / white
    f = torch.where(xyz > 216 / 24389, xyz.clamp_min(1e-12) ** (1 / 3), (24389 / 27 * xyz + 16) / 116)
    return torch.stack([116 * f[:, 1] - 16, 500 * (f[:, 0] - f[:, 1]), 200 * (f[:, 1] - f[:, 2])], dim=1)


def _lab_to_srgb(lab: torch.Tensor) -> torch.Tensor:
    fy = (lab[:, 0] + 16) / 116
    fx, fz = fy + lab[:, 1] / 500, fy - lab[:, 2] / 200
    f = torch.stack([fx, fy, fz], dim=1)
    xyz = torch.where(f**3 > 216 / 24389, f**3, (116 * f - 16) / (24389 / 27))
    xyz = xyz * torch.tensor([0.95047, 1.0, 1.08883], dtype=lab.dtype, device=lab.device).view(1, 3, 1, 1)
    m = torch.tensor([[3.2404542, -1.5371385, -0.4985314], [-0.9692660, 1.8760108, 0.0415560],
                      [0.0556434, -0.2040259, 1.0572252]], dtype=lab.dtype, device=lab.device)
    lin = torch.einsum("ij,tjhw->tihw", m, xyz).clamp(0, 1)
    return torch.where(lin > 0.0031308, 1.055 * lin.clamp_min(1e-12) ** (1 / 2.4) - 0.055, 12.92 * lin)


def lab_fix(sr: torch.Tensor, ref: torch.Tensor) -> torch.Tensor:
    """Per frame, match each Lab channel's mean and std to the reference (Reinhard transfer)."""
    a, b = _srgb_to_lab(sr), _srgb_to_lab(ref)
    dims = (2, 3)
    am, asd = a.mean(dims, keepdim=True), a.std(dims, keepdim=True)
    bm, bsd = b.mean(dims, keepdim=True), b.std(dims, keepdim=True)
    return _lab_to_srgb((a - am) / asd.clamp_min(1e-6) * bsd + bm)


def color_fix(sr: torch.Tensor, ref01: torch.Tensor, mode: str, device: str = "cpu", batch: int = 8) -> torch.Tensor:
    """sr [t, 3, H, W] in [-1, 1], ref01 [t, 3, H, W] in [0, 1] -> [t, 3, H, W] in [-1, 1] (on CPU)."""
    if mode == "none":
        return sr
    outs = []
    for s in range(0, sr.shape[0], batch):
        a, r = sr[s : s + batch].float().to(device), ref01[s : s + batch].float().to(device)
        if mode == "wavelet":
            outs.append(wavelet_fix(a, r * 2 - 1).cpu())
        elif mode == "lab":
            outs.append((lab_fix((a.clamp(-1, 1) + 1) / 2, r) * 2 - 1).cpu())
        else:
            raise ValueError(mode)
    return torch.cat(outs)


# ----------------------------------------------------------------------------------------------------------------
# Temporal chunks.
# ----------------------------------------------------------------------------------------------------------------
def blend(t: int, ranges: list[tuple[int, int]], outs: list[torch.Tensor]) -> torch.Tensor:
    """Linear cross-fade wherever consecutive ranges overlap."""
    acc = torch.zeros((t, *outs[0].shape[1:]), dtype=torch.float32)
    wsum = torch.zeros(t, dtype=torch.float32)
    for i, ((s, e), o) in enumerate(zip(ranges, outs)):
        w = torch.ones(e - s)
        if i > 0 and ranges[i - 1][1] > s:
            n = ranges[i - 1][1] - s
            w[:n] = torch.arange(1, n + 1) / (n + 1)
        if i + 1 < len(ranges) and ranges[i + 1][0] < e:
            n = e - ranges[i + 1][0]
            w[-n:] = torch.minimum(w[-n:], torch.arange(n, 0, -1) / (n + 1))
        acc[s:e] += o[: e - s].float() * w.view(-1, 1, 1, 1)
        wsum[s:e] += w
    return acc / wsum.view(-1, 1, 1, 1)


# ----------------------------------------------------------------------------------------------------------------
# Model execution (in-process or one worker per card).
# ----------------------------------------------------------------------------------------------------------------
def run_ranges(model, video: torch.Tensor, ranges: list[tuple[int, int]], on_range=None,
               checkpoint=None) -> tuple[list[torch.Tensor], list[dict]]:
    """video [t, 3, Hp, Wp] in [-1, 1] -> per range [t_i, 3, Hp, Wp] outputs on CPU, and per range stage times.

    on_range(i, stats, out) is called after range i finishes; it and checkpoint() (called between a range's model
    stages) may raise to abandon the run. Large frames decode in tiles (plan.decode_tiling).
    """
    tiling = decode_tiling(width=video.shape[-1], height=video.shape[-2])
    outs, stats = [], []
    for i, (s, e) in enumerate(ranges):
        x = pad_4n1(video[s:e]).permute(1, 0, 2, 3).contiguous()  # c t h w
        y, st = model.run_chunk(x, tiling=tiling, checkpoint=checkpoint)
        outs.append(y.permute(1, 0, 2, 3)[: e - s].float().cpu())
        stats.append({"range": [s, e], "frames_in": int(x.shape[1]), **json.loads(_struct_json(st))})
        if on_range is not None:
            on_range(i, stats[-1], outs[-1])
    return outs, stats


def _struct_json(st) -> str:
    import msgspec

    return msgspec.json.encode(st).decode()


def load_model(args):
    sys.path.insert(0, HERE)
    import seedvr2_hpu

    seedvr2_hpu.setup(args.device)
    return seedvr2_hpu.Upscaler(device=args.device, vae_split=args.vae_split,
                                vae_conv_max_mem=args.vae_conv_max_mem, seed=args.seed, model=args.model)


def worker_main(args):
    """One card: read the padded video chunk from --worker-in, write the output chunk to --worker-out."""
    t0 = time.perf_counter()
    model = load_model(args)
    load_s = time.perf_counter() - t0
    video = torch.load(args.worker_in)
    runs = []
    for _ in range(args.repeat):
        t1 = time.perf_counter()
        outs, stats = run_ranges(model, video, [(0, video.shape[0])])
        runs.append({"model_wall_s": time.perf_counter() - t1, "stages": stats})
    torch.save(outs[0].to(torch.float16), args.worker_out)
    with open(args.worker_out + ".json", "w") as f:
        json.dump({"load_s": load_s, "runs": runs}, f)


def run_workers(args, video: torch.Tensor, ranges, modules: list[str]):
    os.makedirs(WORK, exist_ok=True)
    tag = f"{os.getpid()}"
    procs, files = [], []
    for i, ((s, e), m) in enumerate(zip(ranges, modules)):
        fin, fout = f"{WORK}/{tag}_in{i}.pt", f"{WORK}/{tag}_out{i}.pt"
        torch.save(video[s:e].clone(), fin)
        env = dict(os.environ, HABANA_VISIBLE_MODULES=m)
        cmd = [sys.executable, os.path.abspath(__file__), "--worker-in", fin, "--worker-out", fout,
               "--device", args.device, "--vae-split", str(args.vae_split),
               "--vae-conv-max-mem", str(args.vae_conv_max_mem), "--seed", str(args.seed),
               "--repeat", str(args.repeat), "--model", args.model]
        procs.append(subprocess.Popen(cmd, env=env))
        files.append((fin, fout))
    rcs = [p.wait() for p in procs]
    if any(rcs):
        raise RuntimeError(f"worker exit codes {rcs}")
    outs, stats = [], []
    for fin, fout in files:
        outs.append(torch.load(fout).float())
        with open(fout + ".json") as f:
            stats.append(json.load(f))
        for p in (fin, fout, fout + ".json"):
            os.remove(p)
    return outs, stats


# ----------------------------------------------------------------------------------------------------------------
# Main.
# ----------------------------------------------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("input", nargs="?")
    ap.add_argument("output", nargs="?")
    ap.add_argument("--model", choices=["3b", "7b"], default="3b", help="SeedVR2 DiT size (seedvr2_hpu.MODELS)")
    ap.add_argument("--height", type=int, default=1080)
    ap.add_argument("--color", choices=["wavelet", "lab", "none"], default="wavelet")
    ap.add_argument("--chunk", type=int, default=0)
    ap.add_argument("--overlap", type=int, default=8)
    ap.add_argument("--modules", default="", help="comma-separated module ids: one worker process per card")
    ap.add_argument("--vae-split", type=int, default=4, help="frames per causal VAE slice (official: 4)")
    ap.add_argument("--vae-conv-max-mem", type=float, default=0.5,
                    help="GiB per VAE conv/norm before spatial splitting (official 0.5); unsplit 1080p convs fail "
                         "Synapse graph compile")
    ap.add_argument("--seed", type=int, default=666)
    ap.add_argument("--repeat", type=int, default=1, help="run the model N times (first = cold recipe compile)")
    ap.add_argument("--device", default="hpu")
    ap.add_argument("--json")
    ap.add_argument("--bicubic", help="also write the bicubic upscale (same size, same audio) here")
    ap.add_argument("--raw-out", help="save the uncorrected SeedVR2 frames (uint8 .npy) for colour-fix variants")
    ap.add_argument("--from-raw", help="skip the model: colour-fix and encode frames saved by --raw-out (CPU only)")
    ap.add_argument("--worker-in")
    ap.add_argument("--worker-out")
    args = ap.parse_args()
    if args.from_raw:
        args.device = "cpu"
    if args.device == "hpu" and not os.environ.get("HABANA_VISIBLE_MODULES") and not args.modules:
        raise SystemExit("set HABANA_VISIBLE_MODULES (module ids, e.g. 6) or --modules; never on production modules 0-5")
    for m in (os.environ.get("HABANA_VISIBLE_MODULES", "") + "," + args.modules).split(","):
        if m.strip() in PRODUCTION_MODULES:
            raise SystemExit(f"module {m} serves production")
    if args.worker_in:
        return worker_main(args)

    timings = {}
    t0 = time.perf_counter()
    frames, fps = read_frames(args.input)
    size = target_size(frames.shape[1], frames.shape[2], args.height)
    ref01 = bicubic(frames, size)
    video, (h, w) = pad16(ref01 * 2 - 1)
    timings["read_resize_s"] = time.perf_counter() - t0

    modules = [m for m in args.modules.split(",") if m]
    t = video.shape[0]
    if args.from_raw:
        ranges, stats = [(0, t)], []
        raw = torch.from_numpy(np.load(args.from_raw)).permute(0, 3, 1, 2).float() / 127.5 - 1
        outs = [F.pad(raw, (0, video.shape[-1] - w, 0, video.shape[-2] - h))]
    elif len(modules) > 1:
        ranges = plan_chunks(t, 0, args.overlap, len(modules))
        t1 = time.perf_counter()
        outs, stats = run_workers(args, video, ranges, modules)
        timings["workers_wall_s"] = time.perf_counter() - t1
    else:
        if modules:
            raise ValueError("one card: set HABANA_VISIBLE_MODULES in the environment instead of --modules")
        t1 = time.perf_counter()
        model = load_model(args)
        timings["load_s"] = time.perf_counter() - t1
        ranges = plan_chunks(t, args.chunk, args.overlap, 1)
        stats = []
        for _ in range(args.repeat):
            t1 = time.perf_counter()
            outs, st = run_ranges(model, video, ranges)
            stats.append({"model_wall_s": time.perf_counter() - t1, "stages": st})
    t1 = time.perf_counter()
    sr = blend(t, ranges, outs)[:, :, :h, :w]
    if args.raw_out:
        np.save(args.raw_out, to_uint8(sr))
    # On the card in the one-process path (CPU took ~160 s for 124 frames at 1080p); CPU for --from-raw / workers.
    sr = color_fix(sr, ref01, args.color, device=args.device if not modules or len(modules) == 1 else "cpu")
    timings["blend_color_s"] = time.perf_counter() - t1
    t1 = time.perf_counter()
    write_video(to_uint8(sr), fps, args.output, args.input)
    timings["encode_mux_s"] = time.perf_counter() - t1
    check = check_duration(args.input, args.output)
    if args.bicubic:
        write_video(to_uint8(ref01 * 2 - 1), fps, args.bicubic, args.input)
        check_duration(args.input, args.bicubic)
    timings["total_s"] = time.perf_counter() - t0
    result = {"input": args.input, "output": args.output, "size": [h, w], "frames": t, "ranges": ranges,
              "color": args.color, "chunk": args.chunk, "overlap": args.overlap, "modules": modules,
              "vae_split": args.vae_split, "timings": timings, "stages": stats, "duration_check": check}
    print(json.dumps(result, indent=1))
    if args.json:
        with open(args.json, "w") as f:
            json.dump(result, f, indent=1)


if __name__ == "__main__":
    main()
