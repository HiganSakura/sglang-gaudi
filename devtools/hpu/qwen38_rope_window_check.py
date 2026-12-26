#!/usr/bin/env python3
"""Check a YaRN-extended Qwen3.8 server's per-request rope ranges (managers/rope_window.py); exits 1 on any failure.

    python qwen38_rope_window_check.py PORT [--native-port 30201] [--needle-tokens 600000,900000] [--shapes-words 140000]

- parity: 5 short text prompts, greedy, thinking off: the answer equals the native server's (--native-port, 0 skips).
- shapes: the vision check's blue square / green circle image after --shapes-words filler words (0 skips).
- namespace: a ~3K-token prompt asked twice native (the second hits the prefix cache), then with an output bound that
  makes it YaRN: no cached tokens may come from the native entries.
- needle: a passphrase sentence at 25%, 50% and 90% of each --needle-tokens prompt (YaRN) is recalled.
"""

import argparse
import base64
import io
import json
import random
import sys
import time
import urllib.request

MODEL = "qwen3.8-27b-abliterated"
NATIVE_WINDOW = 262144
PARITY_PROMPTS = [
    "What is 17 + 25? Answer with the number only.",
    "Name the capital of Australia in one word.",
    "Write one sentence describing a sunrise over the sea.",
    "List the first five prime numbers, comma separated.",
    "Translate 'good morning, how are you?' into French.",
]


def chat(port, content, max_tokens, timeout=3600):
    body = json.dumps({"model": MODEL, "messages": [{"role": "user", "content": content}], "max_tokens": max_tokens,
                       "temperature": 0, "chat_template_kwargs": {"enable_thinking": False}}).encode()
    req = urllib.request.Request(f"http://127.0.0.1:{port}/v1/chat/completions", data=body,
                                 headers={"Content-Type": "application/json"})
    reply = json.load(urllib.request.urlopen(req, timeout=timeout))
    return reply["choices"][0]["message"]["content"].strip(), reply["usage"]


def report(ok, label, detail):
    print(("ok    " if ok else "WRONG ") + f"{label}: {detail}", flush=True)
    return ok


def parity(port, native_port):
    ok = True
    for prompt in PARITY_PROMPTS:
        got, _ = chat(port, prompt, 64)
        want, _ = chat(native_port, prompt, 64)
        ok &= report(got == want, f"parity {prompt[:30]!r}", f"{got[:60]!r} vs native {want[:60]!r}")
    return ok


def shapes_after(port, words):
    from PIL import Image, ImageDraw

    im = Image.new("RGB", (640, 480), (255, 255, 255))
    draw = ImageDraw.Draw(im)
    draw.rectangle([60, 80, 280, 400], fill=(30, 60, 220))
    draw.ellipse([360, 100, 600, 340], fill=(30, 170, 60))
    buf = io.BytesIO()
    im.save(buf, "PNG")
    uri = "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()
    rng = random.Random(0)
    filler = " ".join(rng.choice(["alpha", "beta", "gamma", "delta", "omega"]) for _ in range(words))
    ok = True
    for question, want in (("What colour is the square? One word.", "blue"),
                           ("What colour is the circle? One word.", "green")):
        t = time.time()
        got, usage = chat(port, [{"type": "text", "text": "Ignore these words: " + filler},
                                 {"type": "image_url", "image_url": {"url": uri}},
                                 {"type": "text", "text": question}], 20)
        ok &= report(want in got.lower(), f"shapes after {words} words ({usage['prompt_tokens']} tokens, "
                     f"{time.time() - t:.0f}s)", f"{got!r} (wanted {want!r})")
    return ok


def filler_lines(count, seed):
    rng = random.Random(seed)
    towns = ["Arden", "Brill", "Corvo", "Dunmore", "Elsby", "Fenwick", "Garrow", "Hollin"]
    weather = ["grey", "clear", "windy", "wet", "bright", "foggy"]
    return [f"Log {i}: the sky over {rng.choice(towns)} was {rng.choice(weather)} and {rng.randrange(1000)} carts "
            f"passed the mill." for i in range(count)]


def namespace(port, seed):
    text = "\n".join(filler_lines(220, seed)) + "\nHow many log lines are there? Number only."
    _, first = chat(port, text, 8)
    _, second = chat(port, text, 8)
    cached = lambda usage: (usage.get("prompt_tokens_details") or {}).get("cached_tokens", 0)
    ok = report(cached(second) > 0, "namespace native hit", f"{cached(second)} of {second['prompt_tokens']} cached")
    # An output bound past the native window makes the same prompt YaRN.
    _, yarn = chat(port, text, NATIVE_WINDOW - first["prompt_tokens"] + 1)
    ok &= report(cached(yarn) == 0, "namespace YaRN miss", f"{cached(yarn)} cached")
    return ok


def needle(port, tokens):
    # Tokens a filler line, measured. The same filler for every fraction: each prompt reuses the cached lines before
    # its needle.
    _, usage = chat(port, "\n".join(filler_lines(2000, tokens)), 1)
    per_line = usage["prompt_tokens"] / 2000
    ok = True
    for fraction in (0.25, 0.5, 0.9):
        lines = filler_lines(int(tokens / per_line), tokens)
        code = f"{random.Random(tokens + int(fraction * 100)).randrange(10**5, 10**6)}"
        lines.insert(int(len(lines) * fraction), f"Remember this: the secret passphrase is VIOLET-{code}.")
        text = "\n".join(lines) + "\n\nWhat is the secret passphrase? Answer with the passphrase only."
        t = time.time()
        got, usage = chat(port, text, 24)
        ok &= report(code in got, f"needle at {fraction:.0%} of {usage['prompt_tokens']} tokens "
                     f"({time.time() - t:.0f}s)", f"{got!r} (wanted VIOLET-{code})")
    return ok


def main():
    p = argparse.ArgumentParser()
    p.add_argument("port", type=int)
    p.add_argument("--native-port", type=int, default=30201)
    p.add_argument("--shapes-words", type=int, default=140000)
    p.add_argument("--needle-tokens", default="600000,900000")
    p.add_argument("--skip-namespace", action="store_true")
    # The disk tier keeps the YaRN entry a previous run stored for a seed: a rerun needs a fresh one.
    p.add_argument("--namespace-seed", type=int, default=1)
    args = p.parse_args()
    ok = True
    if args.native_port:
        ok &= parity(args.port, args.native_port)
    if args.shapes_words:
        ok &= shapes_after(args.port, args.shapes_words)
    if not args.skip_namespace:
        ok &= namespace(args.port, args.namespace_seed)
    for tokens in filter(None, args.needle_tokens.split(",")):
        ok &= needle(args.port, int(tokens))
    print("all ok" if ok else "FAILED", flush=True)
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
