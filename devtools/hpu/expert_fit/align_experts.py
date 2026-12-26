#!/usr/bin/env python3
"""Numerical alignment of half-width FP8 experts to the checkpoint's experts, on a Gaudi card, before any fine-tuning.

    HABANA_VISIBLE_MODULES=4 PT_HPU_LAZY_MODE=0 python align_experts.py --layer 3 --experts 0-7 \
        --capture /data/expert_fit/capture/rank0 --out /data/expert_fit/aligned

Each routed expert of ``--layer`` (the teacher: the checkpoint's MXFP4 w1 / w3 / w2, dequantized, with the reference
clamps - gate <= 10, up in [-10, 10] - and the SiLU gate) gets a student of ``--width`` intermediate channels (half of
2304 by default), fitted to the teacher's outputs on the expert's real inputs: the rows the router sent to it in the
calibration capture (dsv4/expert_capture.py, the model's own coding conversations), weighted by their routing weight.
Isotropic synthetic inputs are not used: on them every channel matters alike and half width floors at ~61% error.

Per expert: the student starts from the teacher's ``--width`` channels with the largest mean |activation| x |w2 column|
on its inputs, is optimised with Adam (BF16 matmuls, FP32 weights) over epochs of its rows (``--holdout`` of them kept
out for evaluation), and is quantized to FP8 E4M3 (Gaudi2 range, +-240) per output channel; the FP8 evaluation also
rounds the activations to FP8 per row, as the serving operator does. One JSON line per expert reports the weighted
relative output error after pruning, after alignment and after FP8 on the held-out rows;
``<out>/layer{L:02d}/expert{E:03d}.pt`` holds the FP8 student.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import time

import numpy as np
import torch

CHECKPOINT = "/data/DeepSeek-v4.1-Flash-1017"
FP8_MAX = 240.0  # Gaudi2 E4M3


def parse_range(text: str) -> list:
    out = []
    for part in text.split(","):
        if "-" in part:
            low, high = part.split("-")
            out += list(range(int(low), int(high) + 1))
        else:
            out.append(int(part))
    return out


def teacher_weights(read, layer: int, expert: int, device) -> tuple:
    from sglang.srt.hardware_backend.hpu.dsv4.mxfp4 import dequantize_mxfp4

    def load(name):
        prefix = f"layers.{layer}.ffn.experts.{expert}.{name}"
        packed = read(f"{prefix}.weight").view(np.uint8)
        scales = read(f"{prefix}.scale").view(np.uint8)
        return torch.from_numpy(dequantize_mxfp4(packed, scales)).to(device)

    return load("w1"), load("w3"), load("w2")


def expert_forward(x, w1, w3, w2):
    gate = torch.clamp(x @ w1.t(), max=10.0)
    up = torch.clamp(x @ w3.t(), min=-10.0, max=10.0)
    return (torch.nn.functional.silu(gate) * up) @ w2.t()


def hidden_activations(x, w1, w3):
    gate = torch.clamp(x @ w1.t(), max=10.0)
    up = torch.clamp(x @ w3.t(), min=-10.0, max=10.0)
    return torch.nn.functional.silu(gate) * up


def load_capture(directory: str, layer: int) -> tuple:
    """A layer's captured expert inputs: ``(hidden BF16 [T, 5120], ids I32 [T, k], weights F32 [T, k])``."""
    parts = sorted(name for name in os.listdir(directory) if name.startswith(f"layer{layer:02d}_"))
    if not parts:
        raise FileNotFoundError(f"no capture for layer {layer} in {directory}")
    loaded = [torch.load(os.path.join(directory, name)) for name in parts]
    return tuple(torch.cat([part[key] for part in loaded]) for key in ("hidden", "ids", "weights"))


def quantize_rows(weight: torch.Tensor) -> tuple:
    """Per-output-row FP8 E4M3 with a power-of-two scale, Gaudi2 range."""
    amax = weight.abs().amax(-1, keepdim=True).clamp(min=1e-12)
    scale = torch.exp2(torch.ceil(torch.log2(amax / FP8_MAX)))
    return (weight / scale).to(torch.float8_e4m3fn), scale


def fp8_rows(x: torch.Tensor) -> torch.Tensor:
    """Activations rounded to FP8 per row (the operator's dynamic quantization), back to BF16."""
    amax = x.abs().amax(-1, keepdim=True).float().clamp(min=1e-12)
    scale = amax / FP8_MAX
    return ((x.float() / scale).to(torch.float8_e4m3fn).float() * scale).to(torch.bfloat16)


@torch.no_grad()
def relative_error(student, teacher, batches) -> float:
    """Routing-weighted relative output error over ``(x, weight)`` batches."""
    num = den = 0.0
    for x, weight in batches:
        ys, yt = student(x).float(), teacher(x).float()
        num += (weight[:, None] * (ys - yt).pow(2)).sum().item()
        den += (weight[:, None] * yt.pow(2)).sum().item()
    return math.sqrt(num / max(den, 1e-30))


def batches(x: torch.Tensor, weight: torch.Tensor, size: int, generator=None):
    order = torch.randperm(x.shape[0], generator=generator) if generator is not None else torch.arange(x.shape[0])
    for start in range(0, x.shape[0], size):
        index = order[start : start + size]
        yield x[index], weight[index]


def align(layer, expert, read, capture, args, device) -> dict:
    started = time.perf_counter()
    w1, w3, w2 = teacher_weights(read, layer, expert, device)
    t1, t3, t2 = (w.to(torch.bfloat16) for w in (w1, w3, w2))

    def teacher(x):
        return expert_forward(x, t1, t3, t2)

    hidden, ids, weights = capture
    routed = (ids == expert)
    rows = routed.any(-1).nonzero().squeeze(-1)
    if rows.numel() < 16:
        return {"layer": layer, "expert": expert, "rows": int(rows.numel()), "skipped": "too few routed rows"}
    x_all = hidden[rows].to(device)
    w_all = (weights[rows] * routed[rows]).sum(-1).to(device)
    generator = torch.Generator(device="cpu").manual_seed(expert)
    order = torch.randperm(rows.numel(), generator=generator)
    held = max(1, int(rows.numel() * args.holdout))
    x_eval, w_eval = x_all[order[:held]], w_all[order[:held]]
    x_train, w_train = x_all[order[held:]], w_all[order[held:]]
    evaluation = list(batches(x_eval, w_eval, args.batch))

    # Channel importance: mean |h_j| on the expert's own inputs times the norm of w2's column j.
    with torch.no_grad():
        total = torch.zeros(w1.shape[0], device=device)
        for x, _ in batches(x_train, w_train, args.batch):
            total += hidden_activations(x, t1, t3).float().abs().sum(0)
        score = total / x_train.shape[0] * w2.float().norm(dim=0)
    keep = torch.topk(score, args.width).indices.sort().values

    s1 = torch.nn.Parameter(w1[keep].float().clone())
    s3 = torch.nn.Parameter(w3[keep].float().clone())
    s2 = torch.nn.Parameter(w2[:, keep].float().clone())

    def student(x):
        return expert_forward(x, s1.to(torch.bfloat16), s3.to(torch.bfloat16), s2.to(torch.bfloat16))

    pruned_error = relative_error(student, teacher, evaluation)

    steps_per_epoch = -(-x_train.shape[0] // args.batch)
    optimizer = torch.optim.Adam([s1, s3, s2], lr=args.lr)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, args.epochs * steps_per_epoch)
    for _ in range(args.epochs):
        for x, weight in batches(x_train, w_train, args.batch, generator):
            with torch.no_grad():
                target = teacher(x).float()
            prediction = student(x).float()
            loss = (weight[:, None] * (prediction - target).pow(2)).sum() / (
                (weight[:, None] * target.pow(2)).sum().clamp(min=1e-30)
            )
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            schedule.step()
    aligned_error = relative_error(student, teacher, evaluation)

    q1, c1 = quantize_rows(s1.detach())
    q3, c3 = quantize_rows(s3.detach())
    q2, c2 = quantize_rows(s2.detach())
    d1, d3, d2 = ((q.float() * c).to(torch.bfloat16) for q, c in ((q1, c1), (q3, c3), (q2, c2)))

    def student_fp8(x):
        gate = torch.clamp(fp8_rows(x) @ d1.t(), max=10.0)
        up = torch.clamp(fp8_rows(x) @ d3.t(), min=-10.0, max=10.0)
        middle = fp8_rows((torch.nn.functional.silu(gate) * up).to(torch.bfloat16))
        return middle @ d2.t()

    fp8_error = relative_error(student_fp8, teacher, evaluation)

    directory = os.path.join(args.out, f"layer{layer:02d}")
    os.makedirs(directory, exist_ok=True)
    torch.save(
        {"w1": q1.cpu(), "w1_scale": c1.cpu(), "w3": q3.cpu(), "w3_scale": c3.cpu(), "w2": q2.cpu(),
         "w2_scale": c2.cpu(), "keep": keep.cpu()},
        os.path.join(directory, f"expert{expert:03d}.pt"),
    )
    return {"layer": layer, "expert": expert, "width": args.width, "rows": int(rows.numel()), "pruned": pruned_error,
            "aligned": aligned_error, "fp8": fp8_error, "epochs": args.epochs,
            "seconds": round(time.perf_counter() - started, 1)}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--layer", type=int, required=True)
    parser.add_argument("--experts", default="0-383")
    parser.add_argument("--width", type=int, default=1152)
    parser.add_argument("--capture", required=True)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch", type=int, default=1024)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--holdout", type=float, default=0.1)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()

    import habana_frameworks.torch  # noqa: F401

    from sglang.srt.hardware_backend.hpu.dsv4.prepared_load import MappedShards

    device = torch.device("hpu")
    index = json.load(open(os.path.join(CHECKPOINT, "model.safetensors.index.json")))["weight_map"]
    read = MappedShards(CHECKPOINT, index)
    capture = load_capture(args.capture, args.layer)
    os.makedirs(args.out, exist_ok=True)
    report = open(os.path.join(args.out, f"layer{args.layer:02d}.jsonl"), "a")
    for expert in parse_range(args.experts):
        result = align(args.layer, expert, read, capture, args, device)
        line = json.dumps(result)
        print(line, flush=True)
        report.write(line + "\n")
        report.flush()


if __name__ == "__main__":
    main()
