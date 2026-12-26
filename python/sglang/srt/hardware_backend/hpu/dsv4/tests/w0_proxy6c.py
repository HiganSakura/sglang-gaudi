"""W0 placement at six rows: each prompt alone, then six copies of it at once, then the six prompts at once (96 tokens, so six rows coexist)."""
import json, sys, urllib.request, concurrent.futures as cf
port = sys.argv[1]
prompts = ["The quick brown fox", "def fib(n):", "List three colors:", "Q: What is the capital of France?\nA:",
           "Once upon a time", "import numpy as np\n"]
def run(p):
    body = {"model": "default", "prompt": p, "max_tokens": 96, "temperature": 0.0}
    req = urllib.request.Request(f"http://127.0.0.1:{port}/v1/completions", data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    return json.loads(urllib.request.urlopen(req, timeout=1800).read())["choices"][0]["text"]
alone = {p: run(p) for p in prompts}
with cf.ThreadPoolExecutor(6) as ex:
    copies = {p: list(ex.map(run, [p] * 6)) for p in prompts}
    mixed = list(ex.map(run, prompts))
for p in prompts:
    print(f"{p[:20]!r}: alone {alone[p]!r} copies equal {sum(c == alone[p] for c in copies[p])}/6", flush=True)
print("mixed equal to alone:", sum(m == alone[p] for m, p in zip(mixed, prompts)), "/ 6")
