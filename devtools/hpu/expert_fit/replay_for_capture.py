#!/usr/bin/env python3
"""Replay the model-generated coding conversations as prefills, so a server booted with
``SGLANG_HPU_DSV41_EXPERT_CAPTURE`` records every token's expert inputs (dsv4/expert_capture.py).

    python replay_for_capture.py --port 30099 --data /data/expert_fit/coding.jsonl [--limit N]

Each conversation (the task and the model's answer) is sent through the chat endpoint with one output token, so the
server prefills the whole rendered conversation and decodes once. ``--concurrency`` requests run at a time.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import urllib.request


def prefill(port: int, record: dict) -> int:
    body = json.dumps({
        "model": "default",
        "messages": [
            {"role": "user", "content": f"{record['task']} Use {record['language']}."},
            {"role": "assistant", "content": record["answer"]},
        ],
        "max_tokens": 1,
        "temperature": 0,
    }).encode()
    request = urllib.request.Request(
        f"http://127.0.0.1:{port}/v1/chat/completions", data=body, headers={"Content-Type": "application/json"}
    )
    with urllib.request.urlopen(request, timeout=3600) as response:
        return json.loads(response.read())["usage"]["prompt_tokens"]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, default=30099)
    parser.add_argument("--data", required=True)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--concurrency", type=int, default=8)
    args = parser.parse_args()
    records = [json.loads(line) for line in open(args.data)][: args.limit]
    tokens = done = 0
    with concurrent.futures.ThreadPoolExecutor(args.concurrency) as pool:
        for count in pool.map(lambda record: prefill(args.port, record), records):
            tokens += count
            done += 1
            if done % 100 == 0:
                print(f"{done} / {len(records)} conversations, {tokens} prompt tokens", flush=True)
    print(f"done: {done} conversations, {tokens} prompt tokens", flush=True)


if __name__ == "__main__":
    main()
