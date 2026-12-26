"""Compile the decode search buckets a one-card server can reach, before it takes traffic.

A DeepSeek-V4.1 decode step's CSA2 search length is bucketed (512, 1024, 2048 on the decoded path, the packed path past
2560 tokens), and each bucket is a graph of its own, compiled on first use: ~60 s on one card with the request stalled
(a 1200-token decode averaged 128.8 ms a token over two new buckets, SERVING_PERFORMANCE.md). A prompt in each bucket,
decoding two tokens, compiles it. The prompts are random token ids, so no prefix cache hit shortens one into a smaller
bucket.

usage: python dsv41_warm_buckets.py PORT [MAX_TOTAL_TOKENS]
"""

import json
import random
import sys
import time
import urllib.request

# A prompt inside each decode bucket past the first (which any request compiles): 1024, 2048, then the packed path.
PROMPTS = (600, 1100, 2600)


def generate(port: int, ids: list) -> float:
    body = json.dumps({"input_ids": ids, "sampling_params": {"max_new_tokens": 2, "temperature": 0}}).encode()
    request = urllib.request.Request(
        f"http://127.0.0.1:{port}/generate", data=body, headers={"Content-Type": "application/json"}
    )
    start = time.perf_counter()
    with urllib.request.urlopen(request, timeout=900) as response:
        response.read()
    return time.perf_counter() - start


def main() -> None:
    port = int(sys.argv[1])
    limit = int(sys.argv[2]) if len(sys.argv) > 2 else 4096
    rng = random.Random(0)
    for length in PROMPTS:
        if length + 2 > limit:
            print(f"warm: the {length}-token bucket is past the {limit}-token limit; skipped", flush=True)
            continue
        ids = [rng.randrange(1000, 100000) for _ in range(length)]
        print(f"warm: {length}-token prompt in {generate(port, ids):.1f} s", flush=True)


if __name__ == "__main__":
    main()
