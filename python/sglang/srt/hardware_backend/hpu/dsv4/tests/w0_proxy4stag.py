"""Four streams with a controlled lag: the first pair starts, and the second pair is started once the first pair has
streamed K tokens (argv[2], default 85), so the rows' relative positions match the served run's under a slower
(tapped) step.  Prompts 200 random tokens (seeds 5000..5003), 600 output tokens, ignore_eos; alone runs first."""
import json, sys, threading, time, urllib.request
import numpy as np
port = sys.argv[1]; K = int(sys.argv[2]) if len(sys.argv) > 2 else 85; out = 600
def ids(n, seed): return np.random.default_rng(seed).integers(1000, 30000, size=n).tolist()
prompts = [ids(200, 5000 + i) for i in range(4)]
counts = [0, 0, 0, 0]; texts = ["", "", "", ""]
def stream(i, p):
    body = {"model": "default", "prompt": p, "max_tokens": out, "temperature": 0.0, "ignore_eos": True, "stream": True}
    req = urllib.request.Request(f"http://127.0.0.1:{port}/v1/completions", data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=3600) as r:
        for line in r:
            line = line.decode().strip()
            if not line.startswith("data:") or line == "data: [DONE]": continue
            d = json.loads(line[5:])
            if d.get("choices") and d["choices"][0].get("text"):
                texts[i] += d["choices"][0]["text"]; counts[i] += 1
def run_alone(p):
    body = {"model": "default", "prompt": p, "max_tokens": out, "temperature": 0.0, "ignore_eos": True}
    req = urllib.request.Request(f"http://127.0.0.1:{port}/v1/completions", data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    return json.loads(urllib.request.urlopen(req, timeout=3600).read())["choices"][0]["text"]
alone = [run_alone(p) for p in prompts]
threads = [threading.Thread(target=stream, args=(i, prompts[i])) for i in range(4)]
threads[0].start(); threads[1].start()
while min(counts[0], counts[1]) < K: time.sleep(0.02)
threads[2].start(); threads[3].start()
for t in threads: t.join()
for i, (a, m) in enumerate(zip(alone, texts)):
    k = next((j for j in range(min(len(a), len(m))) if a[j] != m[j]), None)
    print(f"req {i}: equal {a == m}" + ("" if a == m else f"; differs at char {k} of {len(a)}/{len(m)}"), flush=True)
print("mixed equal to alone:", sum(a == m for a, m in zip(alone, texts)), "/ 4", flush=True)
