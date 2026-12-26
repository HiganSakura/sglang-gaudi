"""Prefix-cache correctness against a local server: each request's greedy output and token logprobs with a radix hit
must match the same request run cold (after /flush_cache). Scenarios: a long prompt sent twice, a shared system prompt
with different questions, a multi-turn chat whose second turn extends the first, and sampled (temperature > 0)
requests. Saves every cold output to OUT_JSON, so two servers (radix on / off) can be compared with --compare.

Usage: serve_prefix_cache_check.py PORT OUT_JSON [--compare OTHER_JSON]
"""

import argparse
import json
import urllib.request

parser = argparse.ArgumentParser()
parser.add_argument("port", type=int)
parser.add_argument("out")
parser.add_argument("--compare")
args = parser.parse_args()
base = f"http://127.0.0.1:{args.port}"


def post(path: str, body: dict) -> dict:
    request = urllib.request.Request(base + path, json.dumps(body).encode(), {"Content-Type": "application/json"})
    with urllib.request.urlopen(request, timeout=1800) as r:
        return json.load(r)


def flush() -> None:
    urllib.request.urlopen(urllib.request.Request(base + "/flush_cache", b"", method="POST"), timeout=60).read()


def chat(messages: list, max_tokens: int = 96, temperature: float = 0.0) -> dict:
    out = post(
        "/v1/chat/completions",
        {
            "model": "default",
            "messages": messages,
            "max_tokens": max_tokens,
            "temperature": temperature,
            "logprobs": True,
            "top_logprobs": 5,
            "chat_template_kwargs": {"enable_thinking": False},
        },
    )
    choice = out["choices"][0]
    details = out["usage"].get("prompt_tokens_details") or {}
    return {
        "text": choice["message"]["content"],
        "logprobs": [t["logprob"] for t in choice["logprobs"]["content"]],
        "tokens": [t["token"] for t in choice["logprobs"]["content"]],
        "top": [{c["token"]: c["logprob"] for c in t["top_logprobs"]} for t in choice["logprobs"]["content"]],
        "prompt_tokens": out["usage"]["prompt_tokens"],
        "cached_tokens": details.get("cached_tokens", 0),
    }


def compare(name: str, cold: dict, hit: dict) -> bool:
    same = cold["text"] == hit["text"]
    n = min(len(cold["logprobs"]), len(hit["logprobs"]))
    drift = max((abs(a - b) for a, b in zip(cold["logprobs"][:n], hit["logprobs"][:n])), default=0.0)
    print(
        f"{'PASS' if same else 'FAIL'} {name}: prompt {hit['prompt_tokens']} tok, cached {hit['cached_tokens']}, "
        f"{len(hit['logprobs'])} output tok, max |dlogprob| {drift:.4f}"
    )
    if not same:
        print(f"  cold: {cold['text']!r}\n  hit:  {hit['text']!r}")
        print(f"  {parting(cold, hit)}")
    return same


def parting(cold: dict, hit: dict) -> str:
    """Where two greedy runs part: the step, the |dlogprob| of the tokens they shared before it, and both runs'
    logprobs of the two tokens there (a near tie read two ways is rounding; a wide gap is a wrong state)."""
    tokens = zip(cold.get("tokens", []), hit.get("tokens", []))
    step = next((i for i, (a, b) in enumerate(tokens) if a != b), None)
    if step is None:
        return "no token-level parting recorded"
    shared = max((abs(a - b) for a, b in zip(cold["logprobs"][:step], hit["logprobs"][:step])), default=0.0)
    a, b = cold["tokens"][step], hit["tokens"][step]
    def pair(run):
        return ", ".join(f"{t!r} {run['top'][step].get(t, float('nan')):.3f}" for t in (a, b))
    return f"parts at step {step} (shared steps max |dlogprob| {shared:.4f}); cold: {pair(cold)}; hit: {pair(hit)}"


filler = " ".join(f"Record {i}: the sensor in room {i % 37} read {(i * 7919) % 1000} units at hour {i % 24}." for i in range(700))
system = (
    "You are a meticulous assistant for a building-operations team. Answer questions about the sensor log below "
    "precisely and briefly.\n" + filler[: len(filler) // 3]
)
questions = ["Which room had record 5?", "What did record 12 read?", "Summarize the log format in one sentence."]

results, ok = {}, True

# A long prompt sent twice: the second run hits the checkpoint left by its first run's prefill.
long_messages = [{"role": "user", "content": filler + "\nWhat did record 42 read?"}]
flush()
cold = chat(long_messages)
hit = chat(long_messages)
ok &= compare("long prompt twice", cold, hit)
results["long"] = cold

# A shared system prompt: questions after the first hit the system prompt's state.
for i, question in enumerate(questions):
    messages = [{"role": "system", "content": system}, {"role": "user", "content": question}]
    flush()
    cold = chat(messages)
    results[f"system{i}"] = cold
flush()
for i, question in enumerate(questions):
    hit = chat([{"role": "system", "content": system}, {"role": "user", "content": question}])
    ok &= compare(f"shared system prompt, question {i}", results[f"system{i}"], hit)

# Multi-turn: turn 2 extends turn 1's prompt and answer.
turn1 = [{"role": "system", "content": system}, {"role": "user", "content": "List the first three records."}]
flush()
first = chat(turn1, max_tokens=128)
turn2 = turn1 + [
    {"role": "assistant", "content": first["text"]},
    {"role": "user", "content": "Now give the room of the second one."},
]
hit = chat(turn2)
flush()
cold = chat(turn2)
ok &= compare("multi-turn, turn 2", cold, hit)
results["turn1"], results["turn2"] = first, cold

# Multi-turn after a long answer: turn 2 can hit past turn 1's prompt, on a state its decode tracked (a model whose
# prefix cache snapshots decode steps on a grid, e.g. every 256 tokens).
long_turn1 = [{"role": "system", "content": system}, {"role": "user", "content": "Describe records 0 to 40 one by one."}]
flush()
long_first = chat(long_turn1, max_tokens=700)
long_turn2 = long_turn1 + [
    {"role": "assistant", "content": long_first["text"]},
    {"role": "user", "content": "Which of those records had the highest reading?"},
]
hit = chat(long_turn2)
flush()
cold = chat(long_turn2)
ok &= compare("multi-turn after a 700-token answer, turn 2", cold, hit)
results["long_turn1"], results["long_turn2"] = long_first, cold

# Sampled requests over a cached prefix must run (no greedy-only path).
sampled = [chat(turn2, temperature=0.8)["text"] for _ in range(3)]
sampled_ok = all(sampled)
print(f"{'PASS' if sampled_ok else 'FAIL'} temperature 0.8 over a cached prefix: {[len(s) for s in sampled]} chars")
ok &= sampled_ok

with open(args.out, "w") as f:
    json.dump(results, f, indent=1)
if args.compare:
    with open(args.compare) as f:
        other = json.load(f)
    for key, value in results.items():
        same = other[key]["text"] == value["text"]
        drift = max((abs(a - b) for a, b in zip(other[key]["logprobs"], value["logprobs"])), default=0.0)
        print(f"{'PASS' if same else 'FAIL'} cold {key} vs {args.compare}: max |dlogprob| {drift:.4f}")
        ok &= same
print("ALL PASS" if ok else "SOME FAILED")
