"""W0 placement: each prompt alone, then four copies of it at once, then the four prompts at once (8 tokens each)."""
import json, sys, urllib.request, concurrent.futures as cf
port = sys.argv[1]
prompts = ["The quick brown fox", "def fib(n):", "List three colors:", "Q: What is the capital of France?\nA:"]
def run(p):
    body = {"model": "default", "prompt": p, "max_tokens": 8, "temperature": 0.0}
    req = urllib.request.Request(f"http://127.0.0.1:{port}/v1/completions", data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    return json.loads(urllib.request.urlopen(req, timeout=300).read())["choices"][0]["text"]
alone = {p: run(p) for p in prompts}
with cf.ThreadPoolExecutor(4) as ex:
    copies = {p: list(ex.map(run, [p] * 4)) for p in prompts}
    mixed = list(ex.map(run, prompts))
for p in prompts:
    print(f"{p[:20]!r}: alone {alone[p]!r} copies equal {sum(c == alone[p] for c in copies[p])}/4", flush=True)
print("mixed equal to alone:", sum(m == alone[p] for m, p in zip(mixed, prompts)), "/ 4")
