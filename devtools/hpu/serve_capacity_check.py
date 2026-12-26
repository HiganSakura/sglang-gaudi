"""How many cached conversations survive: N distinct long prompts in turn, then each again, newest first (an oldest-
first revisit of an LRU cache smaller than the set evicts each next one before its turn); a revisit that reuses at
least half its prompt survived (in HBM, host RAM or disk). Prints survivors and the revisit TTFT spread.

Usage: serve_capacity_check.py PORT [--convs 40] [--words 5150] [--tag RUN]
"""

import argparse
import json
import random
import statistics
import time
import urllib.request

parser = argparse.ArgumentParser()
parser.add_argument("port", type=int)
parser.add_argument("--convs", type=int, default=40)
parser.add_argument("--words", type=int, default=5150)
parser.add_argument("--tag", default=str(int(time.time())))
args = parser.parse_args()
url = f"http://127.0.0.1:{args.port}/v1/chat/completions"


def context(seed: str) -> str:
    rng = random.Random(seed)
    vocab = ["river", "stone", "lamp", "copper", "orbit", "maple", "signal", "harbor", "violet", "engine", "quartz"]
    return " ".join(f"{rng.choice(vocab)}{rng.randrange(1000)}" for _ in range(args.words)) + " First word?"


def ask(content: str) -> dict:
    body = {
        "model": "default",
        "messages": [{"role": "user", "content": content}],
        "max_tokens": 1,
        "temperature": 0,
        "stream": True,
        "stream_options": {"include_usage": True},
        "chat_template_kwargs": {"enable_thinking": False},
    }
    request = urllib.request.Request(url, json.dumps(body).encode(), {"Content-Type": "application/json"})
    start, first, usage = time.perf_counter(), None, None
    with urllib.request.urlopen(request, timeout=3600) as response:
        for line in response:
            if not line.startswith(b"data:") or line.strip() == b"data: [DONE]":
                continue
            event = json.loads(line[5:])
            if event.get("choices"):
                first = first or time.perf_counter()
            usage = event.get("usage") or usage
    cached = ((usage or {}).get("prompt_tokens_details") or {}).get("cached_tokens") or 0
    return {"ttft": (first or time.perf_counter()) - start, "prompt": usage["prompt_tokens"], "cached": cached}


prompts = [context(f"{args.tag}-{i}") for i in range(args.convs)]
first = [ask(p) for p in prompts]
time.sleep(3)
again = [ask(p) for p in reversed(prompts)]
survived = [r for r in again if r["cached"] >= r["prompt"] // 2]
cold_ttft = statistics.median(r["ttft"] for r in first)
print(f"{args.convs} conversations of ~{first[0]['prompt']} tokens ({sum(r['prompt'] for r in first)} in all); "
      f"cold TTFT median {cold_ttft:.2f} s")
for name, rows in (("survived", survived), ("lost", [r for r in again if r not in survived])):
    if rows:
        ttfts = sorted(r["ttft"] for r in rows)
        print(f"  {name}: {len(rows)}; revisit TTFT min {ttfts[0]:.2f} median {statistics.median(ttfts):.2f} "
              f"max {ttfts[-1]:.2f} s")
print("revisits (newest first), cached/prompt:", " ".join(f"{r['cached'] * 100 // r['prompt']}%" for r in again))
