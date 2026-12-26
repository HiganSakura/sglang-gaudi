"""Four rows where the last-admitted stream outlives the others: streams 0-2 at `out` tokens, stream 3 at `out`+30,
each alone first, then together (the probe's prompts); prints which concurrent outputs equal their alone run."""
import json, sys, urllib.request, concurrent.futures as cf
import numpy as np
port, out = sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 300
mode = sys.argv[3] if len(sys.argv) > 3 else "tail"
def ids(n, seed): return np.random.default_rng(seed).integers(1000, 30000, size=n).tolist()
prompts = [ids(200, 5000 + i) for i in range(4)]
# "warm": staggered lengths so every row count 4, 3, 2, 1 occurs (and its plan captures); "tail": stream 3 outlives.
outs = [out + 20 * i for i in range(4)] if mode == "warm" else [out, out, out, out + 30]
def run(p, o):
    body = {"model": "default", "prompt": p, "max_tokens": o, "temperature": 0.0}
    req = urllib.request.Request(f"http://127.0.0.1:{port}/v1/completions", data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    return json.loads(urllib.request.urlopen(req, timeout=1800).read())["choices"][0]["text"]
alone = [run(p, o) for p, o in zip(prompts, outs)]
with cf.ThreadPoolExecutor(4) as ex:
    mixed = list(ex.map(run, prompts, outs))
for i, (a, m) in enumerate(zip(alone, mixed)):
    k = next((j for j in range(min(len(a), len(m))) if a[j] != m[j]), None)
    print(f"req {i}: equal {a == m}" + ("" if a == m else f"; differs at char {k} of {len(a)}/{len(m)}"), flush=True)
print("mixed equal to alone:", sum(a == m for a, m in zip(alone, mixed)), "/ 4", flush=True)
