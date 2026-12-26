#!/usr/bin/env python3
"""Decode throughput at a fixed concurrency: random-token prompts of a fixed length, fixed output length, EOS ignored.

    python decode_load.py --port 30200 --concurrency 1 16 64 --input-len 1024 --output-len 256

For each concurrency, ``2 x concurrency`` requests (at least 8) stream through ``/generate`` with that many in flight.
``--sampling model`` sends the checkpoint's generation_config sampling (what the chat endpoint applies by default). Reports aggregate output tokens per second over the run, the median time per output token after the first, and the
median time to the first token. Needs only the standard library.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import random
import statistics
import time
import urllib.request


def sampling_params(port: int, sampling: str) -> dict:
    """greedy: temperature 0. temperature: temperature 1 alone. model: the checkpoint's generation_config.json
    temperature/top_k/top_p/min_p, which the chat endpoint applies to a request that sets none."""
    if sampling == "greedy":
        return {"temperature": 0}
    if sampling == "temperature":
        return {"temperature": 1.0}
    with urllib.request.urlopen(f"http://127.0.0.1:{port}/server_info", timeout=60) as response:
        model_path = json.load(response)["model_path"]
    with open(f"{model_path}/generation_config.json") as f:
        config = json.load(f)
    return {key: config[key] for key in ("temperature", "top_k", "top_p", "min_p") if key in config}


def one_request(port: int, input_len: int, output_len: int, vocab: int, seed: int, sampling: dict) -> tuple:
    rng = random.Random(seed)
    params = {"max_new_tokens": output_len, "ignore_eos": True, **sampling}
    body = json.dumps({
        "input_ids": [rng.randrange(1000, vocab) for _ in range(input_len)],
        "sampling_params": params,
        "stream": True,
    }).encode()
    request = urllib.request.Request(
        f"http://127.0.0.1:{port}/generate", data=body, headers={"Content-Type": "application/json"}
    )
    started = time.perf_counter()
    stamps = []
    tokens = 0
    with urllib.request.urlopen(request, timeout=7200) as response:
        for raw in response:
            if not raw.startswith(b"data:") or raw.startswith(b"data: [DONE]"):
                continue
            stamps.append(time.perf_counter())
            tokens = json.loads(raw[5:])["meta_info"]["completion_tokens"]
    ttft = stamps[0] - started
    tpot = (stamps[-1] - stamps[0]) / max(1, tokens - 1)
    return started, stamps[-1], tokens, ttft, tpot


def run(
    port: int, concurrency: int, input_len: int, output_len: int, vocab: int, requests: int | None, sampling: dict
) -> str:
    count = max(8, 2 * concurrency) if requests is None else requests
    with concurrent.futures.ThreadPoolExecutor(concurrency) as pool:
        results = list(pool.map(
            lambda i: one_request(port, input_len, output_len, vocab, concurrency * 100000 + i, sampling), range(count)
        ))
    begin = min(r[0] for r in results)
    end = max(r[1] for r in results)
    tokens = sum(r[2] for r in results)
    return (f"conc={concurrency}: output {tokens / (end - begin):.1f} tok/s, "
            f"median TPOT {1000 * statistics.median(r[4] for r in results):.1f} ms, "
            f"median TTFT {1000 * statistics.median(r[3] for r in results):.0f} ms ({count} requests)")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, default=30200)
    parser.add_argument("--concurrency", type=int, nargs="+", default=[1, 16, 64])
    parser.add_argument("--input-len", type=int, default=1024)
    parser.add_argument("--output-len", type=int, default=256)
    parser.add_argument("--vocab", type=int, default=150000)
    # Long-context runs: one request a stream, so the timed window is one wave of prefill and decode.
    parser.add_argument("--requests", type=int, default=None, help="requests a concurrency level (default 2x, >= 8)")
    parser.add_argument("--sampling", choices=("greedy", "temperature", "model"), default="greedy",
                        help="see sampling_params()")
    args = parser.parse_args()
    sampling = sampling_params(args.port, args.sampling)
    print(f"sampling {sampling}", flush=True)
    for concurrency in args.concurrency:
        print(run(args.port, concurrency, args.input_len, args.output_len, args.vocab, args.requests, sampling),
              flush=True)


if __name__ == "__main__":
    main()
