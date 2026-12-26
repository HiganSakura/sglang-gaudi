"""Aggregate decode throughput: N concurrent greedy chat requests of M output tokens; prints total output tokens / wall s.

Usage: serve_agg_bench.py PORT CONCURRENCY [TOKENS]
"""

import json
import sys
import threading
import time
import urllib.request

port, n = int(sys.argv[1]), int(sys.argv[2])
tokens = int(sys.argv[3]) if len(sys.argv) > 3 else 256
done = []


def one(i):
    body = json.dumps(
        {
            "model": "default",
            "messages": [{"role": "user", "content": f"Write a detailed essay about topic number {i}: the history of bridges."}],
            "max_tokens": tokens,
            "temperature": 0,
            "ignore_eos": True,
            "chat_template_kwargs": {"enable_thinking": False},
        }
    ).encode()
    request = urllib.request.Request(f"http://localhost:{port}/v1/chat/completions", body, {"Content-Type": "application/json"})
    done.append(json.load(urllib.request.urlopen(request, timeout=1800))["usage"]["completion_tokens"])


start = time.time()
threads = [threading.Thread(target=one, args=(i,)) for i in range(n)]
for t in threads:
    t.start()
for t in threads:
    t.join()
wall = time.time() - start
print(f"concurrency {n}: {sum(done)} tokens in {wall:.1f} s = {sum(done) / wall:.0f} tok/s ({len(done)} requests)")
if len(done) != n:
    sys.exit(f"{n - len(done)} of {n} requests failed")
