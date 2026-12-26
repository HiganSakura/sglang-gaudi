"""Four-row long-output placement: the decode probe's prompts (200 random tokens, seeds 5000..5003), each alone at 600
tokens, then the four together; prints which concurrent outputs equal their alone run and the first differing char."""
import json, sys, urllib.request, concurrent.futures as cf
import numpy as np
port, out = sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 600
def ids(n, seed): return np.random.default_rng(seed).integers(1000, 30000, size=n).tolist()
prompts = [ids(200, 5000 + i) for i in range(4)]
def run(p):
    body = {"model": "default", "prompt": p, "max_tokens": out, "temperature": 0.0}
    req = urllib.request.Request(f"http://127.0.0.1:{port}/v1/completions", data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    return json.loads(urllib.request.urlopen(req, timeout=1800).read())["choices"][0]["text"]
alone = [run(p) for p in prompts]
with cf.ThreadPoolExecutor(4) as ex:
    mixed = list(ex.map(run, prompts))
for i, (a, m) in enumerate(zip(alone, mixed)):
    k = next((j for j in range(min(len(a), len(m))) if a[j] != m[j]), None)
    print(f"req {i}: equal {a == m}" + ("" if a == m else f"; differs at char {k} of {len(a)}/{len(m)}"), flush=True)
print("mixed equal to alone:", sum(a == m for a, m in zip(alone, mixed)), "/ 4", flush=True)
