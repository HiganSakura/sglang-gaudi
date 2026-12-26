"""Four streams with a longer lead for the first pair (prompts 360/360/200/200 tokens): each alone at 600 tokens
(ignore_eos), then the four together; prints which concurrent outputs equal their alone run."""
import json, sys, urllib.request, concurrent.futures as cf
import numpy as np
port = sys.argv[1]; out = 600
def ids(n, seed): return np.random.default_rng(seed).integers(1000, 30000, size=n).tolist()
lens = [int(v) for v in sys.argv[2].split(",")] if len(sys.argv) > 2 else [360, 360, 200, 200]
prompts = [ids(n, 5000 + i) for i, n in enumerate(lens)]
def run(p):
    body = {"model": "default", "prompt": p, "max_tokens": out, "temperature": 0.0, "ignore_eos": True}
    req = urllib.request.Request(f"http://127.0.0.1:{port}/v1/completions", data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    return json.loads(urllib.request.urlopen(req, timeout=1800).read())["choices"][0]["text"]
alone = [run(p) for p in prompts]
with cf.ThreadPoolExecutor(4) as ex:
    mixed = list(ex.map(run, prompts))
for i, (a, m) in enumerate(zip(alone, mixed)):
    k = next((j for j in range(min(len(a), len(m))) if a[j] != m[j]), None)
    print(f"req {i} (prompt {lens[i]}): equal {a == m}" + ("" if a == m else f"; differs at char {k} of {len(a)}/{len(m)}"), flush=True)
print("mixed equal to alone:", sum(a == m for a, m in zip(alone, mixed)), "/ 4", flush=True)
