"""Single-stream decode/prefill timing against a local sglang server.

Usage: serve_single_stream.py PORT [PROMPT_REPEATS ...]   (each repeat of the filler is ~10 tokens)
Prints TTFT, prefill tok/s and the steady decode ms/token per prompt size (512 output tokens, EOS ignored).
"""

import json
import sys
import time
import urllib.request

port = int(sys.argv[1])
sizes = [int(x) for x in sys.argv[2:]] or [1, 400, 3000]
url = f"http://127.0.0.1:{port}/v1/chat/completions"


def run(repeats, max_tokens):
    text = "Background: " + "the quick brown fox jumps over the lazy dog. " * repeats + "Write a long story."
    body = {
        "model": "default",
        "stream": True,
        "max_tokens": max_tokens,
        "temperature": 0,
        "ignore_eos": True,
        "stream_options": {"include_usage": True},
        "chat_template_kwargs": {"enable_thinking": False},
        "messages": [{"role": "user", "content": text}],
    }
    request = urllib.request.Request(url, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    t0 = time.time()
    stamps, prompt_tokens = [], None
    with urllib.request.urlopen(request, timeout=1200) as r:
        for line in r:
            line = line.decode().strip()
            if not line.startswith("data: ") or line == "data: [DONE]":
                continue
            d = json.loads(line[6:])
            if d.get("usage"):
                prompt_tokens = d["usage"].get("prompt_tokens")
            if d.get("choices") and d["choices"][0]["delta"].get("content"):
                stamps.append(time.time())
    ttft = stamps[0] - t0
    steady = stamps[len(stamps) // 4 :]  # skip the first quarter
    decode = (steady[-1] - steady[0]) / (len(steady) - 1)
    print(
        f"prompt {prompt_tokens} tok: TTFT {ttft * 1e3:.0f} ms (prefill {prompt_tokens / ttft:.0f} tok/s), "
        f"decode {decode * 1e3:.2f} ms/token = {1 / decode:.1f} tok/s",
        flush=True,
    )


run(1, 16)
for n in sizes:
    run(n, 512)
