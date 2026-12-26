"""Hierarchical-cache tiers on a live server: a long prompt served cold, then as a hit from HBM, from host RAM (after
other prompts pushed it out of the card's pools) and from disk (after a server restart emptied HBM and RAM). Every hit
must give the HBM hit's greedy text and token logprobs; prints TTFT and cached tokens of each.

Usage:
  serve_tier_check.py PORT STATE.json store --words 10000      # cold + HBM hit; saves the reference to STATE.json
  serve_tier_check.py PORT STATE.json ram [--fill-tokens 330000] # evict from HBM with other prompts, then hit
  serve_tier_check.py PORT STATE.json disk                       # after a restart: the hit comes from disk
Each phase appends its result to STATE.json and compares it with the HBM hit.
"""

import argparse
import json
import random
import time
import urllib.request

parser = argparse.ArgumentParser()
parser.add_argument("port", type=int)
parser.add_argument("state")
parser.add_argument("phase", choices=["store", "ram", "disk", "hit"])
parser.add_argument("--words", type=int, default=10000)
parser.add_argument("--fill-tokens", type=int, default=330000)
parser.add_argument("--tag", default="tier")
args = parser.parse_args()
url = f"http://127.0.0.1:{args.port}/v1/chat/completions"
# The previous request's host backup runs on the scheduler after it finishes; a measured hit starts after it.
SETTLE_S = 3


def context(seed: str, words: int) -> str:
    rng = random.Random(seed)
    vocab = ["river", "stone", "lamp", "copper", "orbit", "maple", "signal", "harbor", "violet", "engine", "quartz"]
    return " ".join(f"{rng.choice(vocab)}{rng.randrange(1000)}" for _ in range(words))


def ask(content: str, max_tokens: int = 32) -> dict:
    body = {
        "model": "default",
        "messages": [{"role": "user", "content": content}],
        "max_tokens": max_tokens,
        "temperature": 0,
        "logprobs": True,
        "stream": True,
        "stream_options": {"include_usage": True},
        "chat_template_kwargs": {"enable_thinking": False},
    }
    request = urllib.request.Request(url, json.dumps(body).encode(), {"Content-Type": "application/json"})
    start, first, text, logprobs, usage = time.perf_counter(), None, "", [], None
    with urllib.request.urlopen(request, timeout=3600) as response:
        for line in response:
            if not line.startswith(b"data:") or line.strip() == b"data: [DONE]":
                continue
            event = json.loads(line[5:])
            for choice in event.get("choices") or []:
                first = first or time.perf_counter()
                text += choice.get("delta", {}).get("content") or ""
                for item in (choice.get("logprobs") or {}).get("content") or []:
                    logprobs.append(item["logprob"])
            usage = event.get("usage") or usage
    cached = ((usage or {}).get("prompt_tokens_details") or {}).get("cached_tokens") or 0
    return {"text": text, "logprobs": logprobs, "ttft": first - start, "prompt": usage["prompt_tokens"], "cached": cached}


def show(name: str, r: dict, reference: dict = None) -> None:
    line = f"{name:9s} prompt {r['prompt']:6d} cached {r['cached']:6d} TTFT {r['ttft']:6.2f} s"
    if reference is not None:
        same_text = r["text"] == reference["text"]
        diff = max((abs(a - b) for a, b in zip(r["logprobs"], reference["logprobs"])), default=0.0)
        line += f"  text {'identical' if same_text else 'DIFFERS'}, max |dlogprob| {diff:.4f}"
    print(line, flush=True)


prompt = context(f"{args.tag}-{args.words}", args.words) + " List the first five words."
state = {}
if args.phase != "store":
    state = json.load(open(args.state))
    prompt = state["prompt"]

if args.phase == "store":
    cold = ask(prompt)
    time.sleep(SETTLE_S)
    hbm = ask(prompt)
    show("cold", cold)
    show("hbm hit", hbm, cold)
    state = {"prompt": prompt, "cold": cold, "hbm": hbm}
elif args.phase == "ram":
    filled, i = 0, 0
    while filled < args.fill_tokens:
        r = ask(context(f"{args.tag}-fill-{time.time()}-{i}", args.words), max_tokens=1)
        filled += r["prompt"]
        i += 1
    print(f"filled {filled} tokens in {i} prompts")
    time.sleep(SETTLE_S)
    state["ram"] = ask(prompt)
    show("ram hit", state["ram"], state["hbm"])
else:
    state[args.phase] = ask(prompt)
    show(f"{args.phase} hit", state[args.phase], state["hbm"])
json.dump(state, open(args.state, "w"))
