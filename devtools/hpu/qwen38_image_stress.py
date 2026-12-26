#!/usr/bin/env python3
"""Stress a running Qwen3.8 server's image path and fail on any wrong answer or error.

    python qwen38_image_stress.py PORT [--rounds 3] [--long-tokens 150000] [--concurrency 4] [--random-sizes N] [--model M]

Each round asks for the colour of solid images at many sizes (up to past the server's pixel cap), two images in
one request, an image after a long text prompt (--long-tokens, 0 skips it), and the same requests concurrently.
Checks /health between phases. Exits 1 on the first error, wrong answer or unhealthy server. --random-sizes N
then asks for N images of distinct random sizes (concurrently): every new shape compiles new graphs, so this is
what a day of real traffic does to device memory.
"""

import argparse
import base64
import io
import json
import random
import sys
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor

from PIL import Image

MODEL = "qwen3.8-27b-abliterated"
COLOURS = {"red": (220, 30, 30), "green": (30, 170, 60), "blue": (30, 60, 220)}
SIZES = [(224, 224), (320, 240), (480, 360), (512, 512), (640, 480), (800, 600), (1024, 768), (1280, 720),
         (1366, 768), (1600, 900), (1920, 1080), (2048, 1536), (2560, 1440), (2880, 1800), (3840, 2160)]


def data_uri(im):
    buf = io.BytesIO()
    im.save(buf, "PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


def ask(port, images, question, prefix=""):
    content = [{"type": "text", "text": prefix}] if prefix else []
    content += [{"type": "image_url", "image_url": {"url": data_uri(im)}} for im in images]
    content.append({"type": "text", "text": question})
    body = json.dumps({"model": MODEL, "messages": [{"role": "user", "content": content}], "max_tokens": 20,
                       "temperature": 0, "chat_template_kwargs": {"enable_thinking": False}}).encode()
    req = urllib.request.Request(f"http://127.0.0.1:{port}/v1/chat/completions", data=body,
                                 headers={"Content-Type": "application/json"})
    return json.load(urllib.request.urlopen(req, timeout=900))["choices"][0]["message"]["content"].strip()


def healthy(port):
    try:
        return urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=10).status == 200
    except Exception:
        return False


def solid(name, size):
    return Image.new("RGB", size, COLOURS[name])


def check(label, got, want):
    if want not in got.lower():
        raise AssertionError(f"{label}: {got!r} (wanted {want!r})")
    print(f"ok    {label}: {got[:40]!r}", flush=True)


def one_size(port, size, name):
    t = time.time()
    got = ask(port, [solid(name, size)], "What single colour fills this image? One word.")
    check(f"{size} {name} {time.time() - t:.1f}s", got, name)


def run(args):
    rng = random.Random(0)
    filler = " ".join(rng.choice(["alpha", "beta", "gamma", "delta", "omega"]) for _ in range(args.long_tokens))
    for rnd in range(args.rounds):
        print(f"== round {rnd + 1}", flush=True)
        for size in SIZES:
            one_size(args.port, size, rng.choice(list(COLOURS)))
        a, b = rng.sample(list(COLOURS), 2)
        got = ask(args.port, [solid(a, (1920, 1080)), solid(b, (1280, 720))],
                  "Name the colour of the first image, then the second, as two words.")
        check(f"two images {a},{b}", got, a)
        check(f"two images {a},{b} (second)", got, b)
        if args.long_tokens:
            name = rng.choice(list(COLOURS))
            t = time.time()
            got = ask(args.port, [solid(name, (2880, 1800))], "What single colour fills this image? One word.",
                      prefix="Ignore these words: " + filler)
            check(f"image after ~{args.long_tokens} words {time.time() - t:.0f}s", got, name)
        jobs = [(rng.choice(SIZES), rng.choice(list(COLOURS))) for _ in range(args.concurrency * 3)]
        with ThreadPoolExecutor(args.concurrency) as pool:
            for f in [pool.submit(one_size, args.port, s, n) for s, n in jobs]:
                f.result()
        if not healthy(args.port):
            raise AssertionError("server unhealthy after the round")
    if args.random_sizes:
        print(f"== {args.random_sizes} random sizes", flush=True)
        seen = set()
        while len(seen) < args.random_sizes:
            seen.add((rng.randrange(64, 3841, 2), rng.randrange(64, 2161, 2)))
        with ThreadPoolExecutor(args.concurrency) as pool:
            for f in [pool.submit(one_size, args.port, s, rng.choice(list(COLOURS))) for s in sorted(seen)]:
                f.result()
        if not healthy(args.port):
            raise AssertionError("server unhealthy after the random sizes")
    print("all ok", flush=True)


def main():
    global MODEL
    p = argparse.ArgumentParser()
    p.add_argument("port", type=int)
    p.add_argument("--rounds", type=int, default=3)
    p.add_argument("--long-tokens", type=int, default=150000)
    p.add_argument("--concurrency", type=int, default=4)
    p.add_argument("--random-sizes", type=int, default=0)
    p.add_argument("--model", default=MODEL, help="the served model name (Qwen4: Qwen4-35B-A3B-abliterated)")
    args = p.parse_args()
    MODEL = args.model
    try:
        run(args)
    except Exception as e:  # report the first failure and stop
        print(f"FAILED: {e}", flush=True)
        sys.exit(1)


if __name__ == "__main__":
    main()
