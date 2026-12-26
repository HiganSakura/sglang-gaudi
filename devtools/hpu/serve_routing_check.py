"""Prefix reuse seen by clients: concurrent multi-turn chats and shared-prefix requests through a server or a gateway,
reporting each request's prompt tokens, cached tokens (usage.prompt_tokens_details, --enable-cache-report) and TTFT.

Usage: serve_routing_check.py PORT [--sessions 6] [--turns 4] [--words 6000] [--shared 6] [--tag RUN]
Every session has its own long context (distinct from other sessions and, by --tag, from earlier runs); each turn adds
the previous answer and a new question, so turn n > 0 can reuse turn n-1's prompt. --shared requests share one long
system prompt and differ in the question. A turn or shared request that reuses nothing landed cold.
"""

import argparse
import json
import random
import threading
import time
import urllib.request

parser = argparse.ArgumentParser()
parser.add_argument("port", type=int)
parser.add_argument("--sessions", type=int, default=6)
parser.add_argument("--turns", type=int, default=4)
parser.add_argument("--words", type=int, default=6000)
parser.add_argument("--shared", type=int, default=6)
parser.add_argument("--tag", default=str(int(time.time())))
args = parser.parse_args()
url = f"http://127.0.0.1:{args.port}/v1/chat/completions"


def context(seed: str, words: int) -> str:
    rng = random.Random(seed)
    vocab = ["river", "stone", "lamp", "copper", "orbit", "maple", "signal", "harbor", "violet", "engine", "quartz"]
    return " ".join(f"{rng.choice(vocab)}{rng.randrange(1000)}" for _ in range(words))


def ask(messages: list, max_tokens: int = 24) -> dict:
    body = {
        "model": "default",
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": 0,
        "stream": True,
        "stream_options": {"include_usage": True},
        "chat_template_kwargs": {"enable_thinking": False},
    }
    request = urllib.request.Request(url, json.dumps(body).encode(), {"Content-Type": "application/json"})
    start, first, text, usage = time.perf_counter(), None, "", None
    with urllib.request.urlopen(request, timeout=1800) as response:
        for line in response:
            if not line.startswith(b"data:") or line.strip() == b"data: [DONE]":
                continue
            event = json.loads(line[5:])
            for choice in event.get("choices") or []:
                piece = choice.get("delta", {}).get("content")
                if piece:
                    first = first or time.perf_counter()
                    text += piece
            usage = event.get("usage") or usage
    cached = ((usage or {}).get("prompt_tokens_details") or {}).get("cached_tokens") or 0
    return {"text": text, "ttft": (first or time.perf_counter()) - start, "prompt": usage["prompt_tokens"], "cached": cached}


rows = []
lock = threading.Lock()


def session(index: int) -> None:
    messages = [{"role": "user", "content": context(f"{args.tag}-{index}", args.words) + " Summarize the first ten words."}]
    for turn in range(args.turns):
        result = ask(messages)
        with lock:
            rows.append(("chat", index, turn, result))
        messages += [{"role": "assistant", "content": result["text"]}, {"role": "user", "content": f"Now word {turn * 7 + 3}?"}]


threads = [threading.Thread(target=session, args=(i,)) for i in range(args.sessions)]
for t in threads:
    t.start()
for t in threads:
    t.join()
system = context(f"{args.tag}-shared", args.words)
for i in range(args.shared):
    rows.append(("shared", 0, i, ask([{"role": "system", "content": system}, {"role": "user", "content": f"Word {i * 13}?"}])))

for kind, index, turn, r in rows:
    print(f"{kind:6s} s{index} t{turn}: prompt {r['prompt']:6d} cached {r['cached']:6d} ({r['cached'] / r['prompt']:5.1%}) "
          f"TTFT {r['ttft']:6.2f} s")
later = [r for kind, _, turn, r in rows if turn > 0]
cold = sum(r["cached"] < r["prompt"] // 2 for r in later)
print(f"reuse: {len(later) - cold} of {len(later)} follow-up requests reused at least half their prompt; "
      f"mean cached {sum(r['cached'] for r in later) / max(1, sum(r['prompt'] for r in later)):.1%}; "
      f"mean TTFT follow-ups {sum(r['ttft'] for r in later) / max(1, len(later)):.2f} s, "
      f"first requests {sum(r['ttft'] for k, _, t, r in rows if t == 0) / max(1, sum(t == 0 for _, _, t, _ in rows)):.2f} s")
