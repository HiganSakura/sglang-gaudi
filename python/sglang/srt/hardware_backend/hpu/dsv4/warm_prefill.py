"""Compile the padded static prefill program for every (row bucket, search bucket), and the decode step for every
search bucket, before serving.

``python -m sglang.srt.hardware_backend.hpu.dsv4.warm_prefill PORT [LENGTHS]`` against a running server
(SERVING_PERFORMANCE.md 419).  One fresh prompt per length; with 128-row chunks and a 2048-token context the default
lengths end a chunk in each of the 16/32/64/128 row buckets at each of the 512/1024/2048 CSA2 search buckets.  A new
recipe compiles on both stages (~2-3 min); a prompt that meets only compiled recipes replays them.  Each prompt also
decodes a few tokens: the decode step is captured once per search bucket (~30-70 s the first time), which would
otherwise stall the first generation that reaches a new bucket.
"""

from __future__ import annotations

import json
import random
import sys
import time
import urllib.request

# Short prompts: each row bucket at the one floor geometry, and the 1024/2048 decode graphs.  Long prompts: one
# just past each power of two up to the 1M context, so every prefill search bucket (one row bucket each past the
# floor) and every decode search bucket compiles at boot (SERVING_PERFORMANCE.md 433).
DEFAULT_LENGTHS = (16, 32, 64, 128, 256, 512, 600, 1040) + tuple((1 << k) + 16 for k in range(11, 20)) + (1048000,)


def warm(port: int, lengths=DEFAULT_LENGTHS) -> None:
    rng = random.Random(time.time_ns())
    for length in lengths:
        # Random token ids: no radix-cache hit, so the whole prompt is prefilled.
        ids = [rng.randint(1000, 60000) for _ in range(length)]
        body = json.dumps({"model": "default", "prompt": ids, "max_tokens": 4, "temperature": 0, "ignore_eos": True}).encode()
        request = urllib.request.Request(
            f"http://127.0.0.1:{port}/v1/completions", body, {"Content-Type": "application/json"}
        )
        start = time.time()
        urllib.request.urlopen(request, timeout=3600).read()
        print(f"length {length:5d}: {time.time() - start:7.1f} s", flush=True)


def main() -> None:
    port = int(sys.argv[1])
    lengths = tuple(int(v) for v in sys.argv[2].split(",")) if len(sys.argv) > 2 else DEFAULT_LENGTHS
    warm(port, lengths)


if __name__ == "__main__":
    main()
