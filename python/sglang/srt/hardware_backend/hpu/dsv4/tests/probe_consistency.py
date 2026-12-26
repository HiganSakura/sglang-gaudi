"""Deterministic greedy outputs for a fixed prompt set, sequential and concurrent; written as JSON."""
import json, sys, urllib.request, concurrent.futures as cf
port, out = sys.argv[1], sys.argv[2]
prompts = [
    ("Q: What is the capital of France?\nA:", 40),
    ("Write one short sentence about the sea.", 60),
    ("1, 2, 3, 4,", 30),
    ("The quick brown fox", 120),
    ("def fib(n):", 80),
    ("Translate to German: Good night.", 25),
    ("List three colors:", 50),
    ("Hello", 200),
]
def run(p, n):
    body = {"model": "default", "prompt": p, "max_tokens": n, "temperature": 0.0}
    req = urllib.request.Request(f"http://127.0.0.1:{port}/v1/completions", data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    r = json.loads(urllib.request.urlopen(req, timeout=300).read())
    c = r["choices"][0]
    return {"text": c["text"], "finish": c.get("finish_reason"), "tokens": r.get("usage", {}).get("completion_tokens")}
def chat(q, n):
    body = {"model": "default", "messages": [{"role": "user", "content": q}], "max_tokens": n, "temperature": 0.0}
    req = urllib.request.Request(f"http://127.0.0.1:{port}/v1/chat/completions", data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    r = json.loads(urllib.request.urlopen(req, timeout=300).read())
    c = r["choices"][0]
    return {"text": c["message"]["content"], "finish": c.get("finish_reason"), "tokens": r.get("usage", {}).get("completion_tokens")}
res = {"sequential": [run(p, n) for p, n in prompts]}
res["chat"] = [chat(q, 64) for q in ("What is 2+2? Answer with one word.", "Name the largest planet. One word.", "Say hi.")]
with cf.ThreadPoolExecutor(3) as ex:
    res["concurrent"] = list(ex.map(lambda pn: run(*pn), prompts[:3]))
json.dump(res, open(out, "w"), indent=1)
for k in ("sequential", "concurrent", "chat"):
    for r in res[k]: print(k, r["finish"], r["tokens"], repr(r["text"][:60]))
