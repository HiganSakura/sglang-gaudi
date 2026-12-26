"""Generate one MiniMax-H3 clip through a server's /v1/videos endpoint: submit, poll, download, report the wall time.

Usage: minimax_h3_request.py PORT OUT_MP4 [--host 127.0.0.1] [--task ref2va|t2va|fl2va] [--prompt TEXT] [--seconds 5] [--steps 50]
                             [--seed 2101] [--short-edge 768] [--aspect-ratio auto]
                             [--reference image|video|video_audio|audio=PATH_OR_URI ...]
                             [--first-frame PATH] [--last-frame PATH]
                             [--spectrum WARMUP,WINDOW,FLEX | --exact] [--sparse-dense-steps N]
The production server is Ref2VA: a request needs at least one --reference (role "reference"), in the order the
prompt's one-based <Picture N> / <Video N> / <Audio N> tags count them; keyframes are optional. A local path is sent
as a file:// URI and must be readable by the server; http(s):// and data: URIs pass through. The server skips steps
with Spectrum by default (--minimax-h3-spectrum); --exact runs every step.
"""

import argparse
import json
import os
import time
import urllib.request


def _call(url, body=None, timeout=3600):
    data = None if body is None else json.dumps(body).encode()
    request = urllib.request.Request(url, data, {"Content-Type": "application/json"})
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return response.read()


def _uri(value):
    if value.startswith(("http://", "https://", "data:", "file://")):
        return value
    return "file://" + os.path.abspath(value)


def _conditions(args):
    conditions = []
    for reference in args.reference:
        kind, _, value = reference.partition("=")
        if kind not in ("image", "video", "video_audio", "audio") or not value:
            raise SystemExit(f"--reference takes TYPE=PATH_OR_URI with TYPE image|video|video_audio|audio: {reference}")
        conditions.append({"type": kind, "uri": _uri(value), "role": "reference"})
    for path, index in ((args.first_frame, 0), (args.last_frame, -1)):
        if path:
            uri = "file://" + os.path.abspath(path)
            conditions.append({"type": "image", "uri": uri, "role": "keyframe", "frame_index": index})
    return conditions


def _wait_idle(base, quiet_seconds):
    """Block until GET /v1/videos lists no queued / in_progress job and none was created for quiet_seconds."""
    while True:
        jobs = json.loads(_call(f"{base}?limit=100", timeout=60))["data"]
        busy = [j["id"] for j in jobs if j["status"] in ("queued", "in_progress")]
        last = max((j["created_at"] for j in jobs), default=0)
        idle_for = time.time() - max(last, max((j.get("completed_at") or 0 for j in jobs), default=0))
        if not busy and idle_for >= quiet_seconds:
            print(f"server idle for {idle_for:.0f} s", flush=True)
            return
        print(f"waiting: {len(busy)} job(s) queued/running, idle for {max(idle_for, 0):.0f} s", flush=True)
        time.sleep(15)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("port", type=int)
    parser.add_argument("out")
    parser.add_argument("--host", default="127.0.0.1", help="the server's address (in Kubernetes: the minimax-h3 "
                        "Service or the pod IP)")
    parser.add_argument("--task", default="ref2va", choices=["ref2va", "t2va", "fl2va"])
    parser.add_argument("--prompt", default="A fox walks through fresh snow in a quiet forest, footsteps crunching, "
                        "soft winter wind.")
    parser.add_argument("--seconds", type=float, default=5.0)
    parser.add_argument("--steps", type=int, default=50, help="sigma points, terminal zero included")
    parser.add_argument("--seed", type=int, default=2101)
    parser.add_argument("--short-edge", type=int, default=768, help="768 is the released, verified canvas")
    parser.add_argument("--aspect-ratio", default="auto", help="auto: 16:9 for t2va / ref2va, the keyframe's for fl2va")
    parser.add_argument("--reference", action="append", default=[], help="TYPE=PATH_OR_URI, repeatable")
    parser.add_argument("--first-frame")
    parser.add_argument("--last-frame")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--spectrum", help="approximate step skipping: warmup steps, window size, flex window "
                      "(the cookbook's 11,5,1.0); omitted takes the server's default")
    mode.add_argument("--exact", action="store_true", help="run every step (\"enable_spectrum\": false)")
    parser.add_argument("--sparse-dense-steps", type=int, help="block-sparse attention (approximate) from this denoise "
                        "step on (\"sparse_attention_dense_steps\")")
    parser.add_argument("--wait-idle", type=float, metavar="SECONDS", help="before submitting, wait until the server "
                        "has had no queued or running job for this long (a test must not jump ahead of customers)")
    args = parser.parse_args()

    base =f"http://{args.host}:{args.port}/v1/videos"
    body = {
        "model": "MiniMaxAI/MiniMax-H3",
        "prompt": args.prompt,
        "seconds": args.seconds,
        "task": args.task,
        "conditions": _conditions(args),
        "target": {"short_edge": args.short_edge, "aspect_ratio": args.aspect_ratio,
                   "duration_seconds": args.seconds},
        "num_outputs_per_prompt": 1,
        "num_inference_steps": args.steps,
        "flow_shift": 12.0,
        "audio_flow_shift": 3.0,
        "seed": args.seed,
    }
    if args.sparse_dense_steps is not None:
        body["sparse_attention_dense_steps"] = args.sparse_dense_steps
    if args.exact:
        body["enable_spectrum"] = False
    if args.spectrum:
        warmup, window, flex = args.spectrum.split(",")
        body["enable_spectrum"] = True
        body["spectrum_params"] = {"warmup_steps": int(warmup), "window_size": float(window),
                                   "flex_window": float(flex)}
    if args.wait_idle:
        _wait_idle(base, args.wait_idle)
    start = time.time()
    job = json.loads(_call(base, body))
    print("submitted", job["id"], flush=True)
    while True:
        status = json.loads(_call(f"{base}/{job['id']}", timeout=60))
        if status["status"] in ("completed", "failed"):
            break
        time.sleep(2)
    wall = time.time() - start
    if status["status"] == "failed":
        raise SystemExit(f"failed after {wall:.1f} s: {json.dumps(status)[:2000]}")
    with open(args.out, "wb") as f:
        f.write(_call(f"{base}/{job['id']}/content"))
    print(f"completed in {wall:.1f} s -> {args.out} ({os.path.getsize(args.out)} bytes)", flush=True)


if __name__ == "__main__":
    main()
