"""Compare a gateway with a server behind it: the same greedy requests, as OpenAI clients (sub2api) send them, must
give the same answers through both. Covers chat (thinking on/off, reasoning_content), streaming with usage, tool calls,
logprobs, JSON mode, /v1/completions, /v1/models and the health endpoints; prints each request's TTFT both ways.

Usage: serve_gateway_compat.py DIRECT_PORT GATEWAY_PORT
"""

import json
import sys
import time
import urllib.request

direct, gateway = (f"http://127.0.0.1:{p}" for p in sys.argv[1:3])
MODEL = "qwen3.8-27b-abliterated"
TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "get_weather",
            "description": "Current weather of a city",
            "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]},
        },
    }
]
REQUESTS = {
    "chat_no_thinking": {
        "messages": [{"role": "user", "content": "Name three prime numbers above 100."}],
        "max_tokens": 48,
        "chat_template_kwargs": {"enable_thinking": False},
    },
    "chat_thinking": {"messages": [{"role": "user", "content": "What is 17 * 23?"}], "max_tokens": 160},
    "chat_logprobs": {
        "messages": [{"role": "user", "content": "Say hello in French."}],
        "max_tokens": 8,
        "logprobs": True,
        "top_logprobs": 2,
        "chat_template_kwargs": {"enable_thinking": False},
    },
    "tool_call": {
        "messages": [{"role": "user", "content": "What's the weather in Paris right now?"}],
        "tools": TOOLS,
        "tool_choice": "auto",
        "max_tokens": 200,
        "chat_template_kwargs": {"enable_thinking": False},
    },
    "json_mode": {
        "messages": [{"role": "user", "content": "Give a JSON object with keys a and b set to 1 and 2."}],
        "response_format": {"type": "json_object"},
        "max_tokens": 32,
        "chat_template_kwargs": {"enable_thinking": False},
    },
}
VOLATILE = {"id", "created", "system_fingerprint", "cached_tokens", "prompt_tokens_details", "metadata"}


def strip(value):
    if isinstance(value, dict):
        return {k: strip(v) for k, v in value.items() if k not in VOLATILE}
    if isinstance(value, list):
        return [strip(v) for v in value]
    return value


def post(base, path, body, stream=False):
    request = urllib.request.Request(base + path, json.dumps(body).encode(), {"Content-Type": "application/json"})
    start = time.perf_counter()
    with urllib.request.urlopen(request, timeout=600) as response:
        if not stream:
            return json.load(response), time.perf_counter() - start, response.headers.get("Content-Type")
        events, first = [], None
        for line in response:
            line = line.decode().strip()
            if not line.startswith("data:"):
                continue
            first = first or time.perf_counter() - start
            payload = line[5:].strip()
            events.append(payload if payload == "[DONE]" else json.loads(payload))
        return events, first, response.headers.get("Content-Type")


def stream_text(events):
    content, reasoning, usage = "", "", None
    for event in events:
        if event == "[DONE]":
            continue
        for choice in event.get("choices", []):
            delta = choice.get("delta", {})
            content += delta.get("content") or ""
            reasoning += delta.get("reasoning_content") or ""
        usage = event.get("usage") or usage
    return content, reasoning, usage


failures = 0


def check(name, same, detail=""):
    global failures
    failures += not same
    print(f"{'ok  ' if same else 'FAIL'} {name} {detail}")


for name, body in REQUESTS.items():
    body = {"model": MODEL, "temperature": 0, **body}
    (a, ta, _), (b, tb, _) = post(direct, "/v1/chat/completions", body), post(gateway, "/v1/chat/completions", body)
    same = strip(a) == strip(b)
    check(name, same, f"direct {ta * 1e3:.0f} ms, gateway {tb * 1e3:.0f} ms")
    if not same:
        print("  direct :", json.dumps(strip(a))[:600])
        print("  gateway:", json.dumps(strip(b))[:600])
    if name == "tool_call":
        calls = b["choices"][0]["message"].get("tool_calls")
        check("tool_call has tool_calls", bool(calls), json.dumps(calls)[:200])
    if name == "chat_thinking":
        check("reasoning_content separated", bool(b["choices"][0]["message"].get("reasoning_content")))

body = {
    "model": MODEL,
    "temperature": 0,
    "stream": True,
    "stream_options": {"include_usage": True},
    "messages": [{"role": "user", "content": "Count from one to ten in words."}],
    "max_tokens": 64,
}
(ea, fa, ca), (eb, fb, cb) = post(direct, "/v1/chat/completions", body, True), post(gateway, "/v1/chat/completions", body, True)
sa, sb = stream_text(ea), stream_text(eb)
check("stream text+reasoning", sa[:2] == sb[:2], f"TTFT direct {fa * 1e3:.0f} ms, gateway {fb * 1e3:.0f} ms; {cb}")
check("stream usage chunk", sb[2] is not None and sa[2]["completion_tokens"] == sb[2]["completion_tokens"], str(sb[2]))
check("stream [DONE]", eb[-1] == "[DONE]")

body = {"model": MODEL, "prompt": "The capital of Japan is", "max_tokens": 8, "temperature": 0}
(a, ta, _), (b, tb, _) = post(direct, "/v1/completions", body), post(gateway, "/v1/completions", body)
check("completions", strip(a) == strip(b), f"direct {ta * 1e3:.0f} ms, gateway {tb * 1e3:.0f} ms")

models = json.load(urllib.request.urlopen(gateway + "/v1/models", timeout=30))
check("/v1/models lists the model", any(m["id"] == MODEL for m in models["data"]), json.dumps(models)[:200])
for path in ("/health", "/readiness"):
    with urllib.request.urlopen(gateway + path, timeout=30) as response:
        check(path, response.status == 200)
print(f"{failures} failures")
sys.exit(1 if failures else 0)
