"""Recall of codes placed at several depths of a long prompt (tokens ~= 32 per filler sentence)."""
import json, sys, time, urllib.request
port, total = sys.argv[1], int(sys.argv[2])
filler = ("The weather report for the valley said the morning would be cool and the afternoon mild, with light wind "
          "from the west and a few clouds over the hills. ")
n = total // 32
for code, frac in (("4817", 0.05), ("6264", 0.5), ("3071", 0.95)):
    before = int(n * frac)
    p = "Read carefully.\n" + filler * before + f"Remember this: the secret code is {code}.\n" + filler * (n - before) + \
        "\nQuestion: what is the secret code? Answer: the secret code is"
    body = json.dumps({"model": "x", "prompt": p, "max_tokens": 6, "temperature": 0}).encode()
    t0 = time.time()
    r = json.load(urllib.request.urlopen(urllib.request.Request(f"http://127.0.0.1:{port}/v1/completions", body, {"Content-Type": "application/json"}), timeout=7200))
    print(code, "at", frac, "of", r["usage"]["prompt_tokens"], repr(r["choices"][0]["text"]), f"{time.time() - t0:.1f} s", flush=True)
