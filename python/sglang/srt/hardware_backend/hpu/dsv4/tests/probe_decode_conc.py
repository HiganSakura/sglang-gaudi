"""Decode concurrency through one endpoint.

argv: port, concurrency list (e.g. 1,2,4), prompt tokens, output tokens.
For each N: N requests with distinct random prompts start together (streamed, greedy, ignore_eos).  Prints each
request's TTFT and TPOT, and the aggregate decode rate over the window in which all N are decoding (from the last
first token to the first finish).  Then, for the largest N, each request alone: whether its greedy output equals the
concurrent one.
"""
import json, random, sys, threading, time, urllib.request

PORT, LEVELS, P, O = sys.argv[1], [int(v) for v in sys.argv[2].split(",")], int(sys.argv[3]), int(sys.argv[4])
URL = f"http://127.0.0.1:{PORT}/v1/completions"


def ids(n, seed):
    rng = random.Random(seed)
    return [rng.randint(1000, 60000) for _ in range(n)]


def stream(prompt, max_tokens):
    body = {"model": "x", "prompt": prompt, "max_tokens": max_tokens, "temperature": 0, "stream": True,
            "ignore_eos": True}
    t0, stamps, text = time.time(), [], []
    req = urllib.request.Request(URL, json.dumps(body).encode(), {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=7200) as response:
        for raw in response:
            line = raw.decode().strip()
            if not line.startswith("data:") or line == "data: [DONE]":
                continue
            data = json.loads(line[5:])
            if data.get("choices") and data["choices"][0].get("text"):
                stamps.append(time.time())
                text.append(data["choices"][0]["text"])
    return {"start": t0, "stamps": stamps, "text": "".join(text)}


def run(n, seed0):
    results = [None] * n
    threads = [threading.Thread(target=lambda i=i: results.__setitem__(i, stream(ids(P, seed0 + i), O)))
               for i in range(n)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    return results


last = None
def run_tokens(n, seed0, tokens):
    results = [None] * n
    threads = [threading.Thread(target=lambda i=i: results.__setitem__(i, stream(ids(P, seed0 + i), tokens)))
               for i in range(n)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    return results


for n in LEVELS:
    # Warm: the first steps of a new batch size compile and record its plans; keep that out of the measurement.
    run_tokens(n, 9000, 160)
    results = run(n, 5000)
    lo = max(r["stamps"][0] for r in results)
    hi = min(r["stamps"][-1] for r in results)
    window = sum(sum(1 for s in r["stamps"] if lo < s <= hi) for r in results)
    for i, r in enumerate(results):
        s = r["stamps"]
        print(f"N={n} req {i}: ttft {s[0] - r['start']:.2f} s, tpot {(s[-1] - s[0]) / max(len(s) - 1, 1) * 1e3:.1f} ms, "
              f"{len(s)} chunks", flush=True)
    rate = window / (hi - lo) if hi > lo else float("nan")
    print(f"N={n}: all-decoding window {hi - lo:.1f} s, aggregate decode {rate:.1f} tok/s", flush=True)
    last = (n, results)

n, results = last
same = 0
for i in range(n):
    alone = stream(ids(P, 5000 + i), O)
    same += alone["text"] == results[i]["text"]
    if alone["text"] != results[i]["text"]:
        a, c = alone["text"], results[i]["text"]
        k = next((j for j in range(min(len(a), len(c))) if a[j] != c[j]), min(len(a), len(c)))
        print(f"req {i}: concurrent output differs from alone at char {k}: {a[k:k + 40]!r} vs {c[k:k + 40]!r}", flush=True)
print(f"N={n}: {same} of {n} concurrent outputs equal to the request alone", flush=True)
