#!/usr/bin/env python3
"""Long-context check: a secret line hidden at a given depth in a long filler of code, then a question about it.

    python long_context_check.py --port 30100 --tokens 64000 128000 250000 [--depth 0.5]

One request per length through the chat endpoint, greedy; reports the prompt tokens the server counted, the wall time to
the first token (the prefill), the decode rate of the answer and whether the answer contains the secret.
"""

from __future__ import annotations

import argparse
import json
import random
import time
import urllib.request

FILLER = '''def process_record_{n}(record, table):
    """Normalise one record and merge it into the table."""
    key = record.get("id", {n})
    value = sum(int(part) for part in str(record.get("value", 0)).split(",") if part.strip())
    table[key] = table.get(key, 0) + value * {m}
    return table

'''
CHARS_PER_TOKEN = 3.2  # this filler under the model's tokenizer, about; the server reports the exact count


def build(tokens: int, depth: float, secret: int) -> str:
    blocks, n = [], 0
    while sum(len(b) for b in blocks) < tokens * CHARS_PER_TOKEN:
        blocks.append(FILLER.format(n=n, m=n % 7 + 1))
        n += 1
    blocks.insert(int(len(blocks) * depth), f"# NOTE: the deployment secret is {secret}. Remember it.\n\n")
    return "".join(blocks)


def ask(port: int, text: str) -> tuple:
    body = json.dumps({
        "model": "default",
        "messages": [{"role": "user", "content": text + "\nWhat is the deployment secret mentioned in the code above? "
                                                         "Answer with the number only."}],
        "max_tokens": 32, "temperature": 0, "stream": True,
        # The answer, not a reasoning trace that the reasoning parser would move out of the content.
        "chat_template_kwargs": {"enable_thinking": False},
    }).encode()
    request = urllib.request.Request(
        f"http://127.0.0.1:{port}/v1/chat/completions", data=body, headers={"Content-Type": "application/json"}
    )
    started = time.perf_counter()
    first = None
    stamps, answer = [], ""
    with urllib.request.urlopen(request, timeout=7200) as response:
        for raw in response:
            if not raw.startswith(b"data:") or raw.startswith(b"data: [DONE]"):
                continue
            now = time.perf_counter()
            delta = json.loads(raw[5:])["choices"][0]["delta"].get("content") or ""
            if first is None:
                first = now - started
            stamps.append(now)
            answer += delta
    rate = (len(stamps) - 1) / (stamps[-1] - stamps[0]) if len(stamps) > 1 else 0.0
    return answer, first, rate


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, default=30100)
    parser.add_argument("--tokens", type=int, nargs="+", default=[64000, 128000, 250000])
    parser.add_argument("--depth", type=float, default=0.5)
    args = parser.parse_args()
    for tokens in args.tokens:
        secret = random.randint(10000, 99999)
        answer, first, rate = ask(args.port, build(tokens, args.depth, secret))
        print(f"~{tokens} tokens, secret at {args.depth:.0%}: {'OK' if str(secret) in answer else 'MISS'} "
              f"(answer {answer.strip()!r}, secret {secret}); prefill {first:.1f} s; decode {rate:.1f} tok/s", flush=True)


if __name__ == "__main__":
    main()
