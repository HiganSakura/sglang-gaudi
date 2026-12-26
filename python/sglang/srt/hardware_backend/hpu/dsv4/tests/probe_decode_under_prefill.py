"""Decode token gaps while a long prompt is prefilled (argv: port, prompt tokens [8192], streams [4]).

Four streamed greedy requests of short prompts and 600 output tokens; 3 s in, one request of a random-token prompt
of the given length and 8 output tokens. For each stream prints the median token gap before the long request was
sent, and the median and largest gap between its send and its first token (the prefill window)."""
import json, random, statistics, sys, threading, time, urllib.request

PORT = sys.argv[1]
PROMPT = int(sys.argv[2]) if len(sys.argv) > 2 else 8192
STREAMS = int(sys.argv[3]) if len(sys.argv) > 3 else 4
URL = f"http://127.0.0.1:{PORT}/v1/completions"


def stream(prompt, max_tokens, stamps):
    body = {"model": "x", "prompt": prompt, "max_tokens": max_tokens, "temperature": 0, "stream": True,
            "ignore_eos": True}
    req = urllib.request.Request(URL, json.dumps(body).encode(), {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=3600) as response:
        for raw in response:
            line = raw.decode().strip()
            if line.startswith("data:") and line != "data: [DONE]":
                data = json.loads(line[5:])
                if data.get("choices") and data["choices"][0].get("text"):
                    stamps.append(time.time())


stamps = [[] for _ in range(STREAMS)]
threads = [threading.Thread(target=stream, args=(f"Story {i}: once upon a time", 600, stamps[i])) for i in range(STREAMS)]
for t in threads:
    t.start()
time.sleep(3.0)
rng = random.Random(0)
long_stamps = []
sent = time.time()
long_thread = threading.Thread(target=stream, args=([rng.randrange(1000, 100000) for _ in range(PROMPT)], 8, long_stamps))
long_thread.start()
long_thread.join()
first = long_stamps[0] if long_stamps else time.time()
for t in threads:
    t.join()
print(f"long prompt {PROMPT} tokens: TTFT {first - sent:.2f} s", flush=True)
for i, s in enumerate(stamps):
    gaps = [(b - a) * 1e3 for a, b in zip(s, s[1:])]
    before = [g for a, g in zip(s[1:], gaps) if a < sent]
    during = [g for a, g in zip(s[1:], gaps) if sent <= a <= first + 0.5]
    print(f"stream {i}: before median {statistics.median(before) if before else float('nan'):.1f} ms; "
          f"during median {statistics.median(during) if during else float('nan'):.1f} ms, "
          f"max {max(during) if during else float('nan'):.0f} ms ({len(during)} tokens)", flush=True)
