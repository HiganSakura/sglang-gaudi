"""Does one server's OpenAI surface work as clients (sub2api) use it? Greedy requests; exits non-zero on a failure.

    serve_features_check.py PORT [MODEL] [--tool-rounds]

Checks: thinking on splits reasoning_content from content (no think markers left in either); thinking off leaves no
reasoning_content; a tool call comes back parsed (tool_calls with the function's name and JSON arguments naming the
city, finish_reason tool_calls), also streamed; the tool's result turned into an answer; JSON mode returns JSON;
logprobs come back; /v1/models lists MODEL. Prints each answer's head, so a wrong-but-parsed answer is visible.
``--tool-rounds``: instead, the tool-call round trip over TOOL_CASES (each asked with thinking off and on, offered all
four tools or only its own): how many calls come back parsed and how many answers use the tool's result.
"""

from __future__ import annotations

import json
import sys
import urllib.request

args = [a for a in sys.argv[1:] if not a.startswith("--")]
port = int(args[0])
MODEL = args[1] if len(args) > 1 else "Qwen4-35B-A3B-abliterated"
TOOL_ROUNDS = "--tool-rounds" in sys.argv
BASE = f"http://127.0.0.1:{port}"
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
failures = 0


def post(body: dict, stream: bool = False):
    body = {"model": MODEL, "temperature": 0, **body, "stream": stream}
    request = urllib.request.Request(
        BASE + "/v1/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json"}
    )
    with urllib.request.urlopen(request, timeout=600) as response:
        if not stream:
            return json.load(response)
        return [
            json.loads(line[5:]) for line in (raw.decode().strip() for raw in response)
            if line.startswith("data:") and line[5:].strip() != "[DONE]"
        ]


def check(name: str, ok: bool, detail: str = "") -> None:
    global failures
    failures += not ok
    print(f"{'ok  ' if ok else 'FAIL'} {name}: {detail[:240]}", flush=True)


MARKERS = ("<think>", "</think>")

# (question, tool, arguments' key and the value the question names, the tool's result, strings one of which the answer
# must hold)
TOOL_CASES = [
    ("What's the weather in Paris right now?", "get_weather", "city", "paris", {"temp_c": 14, "sky": "rain"}, "14"),
    ("How warm is it in Tokyo at the moment?", "get_weather", "city", "tokyo", {"temp_c": 27, "sky": "clear"}, "27"),
    ("Is it raining in London?", "get_weather", "city", "london", {"temp_c": 9, "sky": "heavy rain"}, "rain"),
    ("Weather in Cairo please.", "get_weather", "city", "cairo", {"temp_c": 33, "sky": "sunny"}, "33"),
    ("What is Apple's stock price now?", "get_stock_price", "symbol", "aapl", {"price_usd": 187.42}, "187.42"),
    ("Look up the current price of NVDA.", "get_stock_price", "symbol", "nvda", {"price_usd": 905.1}, "905.1"),
    ("What time is it in New York?", "get_time", "timezone", "new", {"time": "14:35"}, ("14:35", "2:35")),
    ("Tell me the local time in Berlin.", "get_time", "timezone", "berlin", {"time": "08:05"}, "08:05"),
    ("How many users signed up today? Use the analytics tool.", "count_signups", "day", "today", {"count": 1342}, ("1342", "1,342")),
    ("What's the weather in Sydney, and should I bring an umbrella?", "get_weather", "city", "sydney",
     {"temp_c": 18, "sky": "showers"}, "18"),
]
ALL_TOOLS = [
    {"type": "function", "function": {"name": name, "description": description, "parameters": {
        "type": "object", "properties": {key: {"type": "string"}}, "required": [key]}}}
    for name, key, description in (
        ("get_weather", "city", "Current weather of a city"),
        ("get_stock_price", "symbol", "Latest price of a stock ticker symbol"),
        ("get_time", "timezone", "Current local time in a city or IANA timezone"),
        ("count_signups", "day", "Number of user sign-ups on a day (today, yesterday or YYYY-MM-DD)"),
    )
]


def tool_rounds() -> None:
    parsed = answered = total = 0
    for offered, thinking in (("all", False), ("all", True), ("one", False), ("one", True)):
        for question, tool, key, value, result, expected in TOOL_CASES:
            total += 1
            kwargs = {"chat_template_kwargs": {"enable_thinking": thinking}}
            tools = ALL_TOOLS if offered == "all" else [t for t in ALL_TOOLS if t["function"]["name"] == tool]
            first = post({"messages": [{"role": "user", "content": question}], "tools": tools, "max_tokens": 1024,
                          **kwargs})
            calls = first["choices"][0]["message"].get("tool_calls") or []
            try:
                arguments = json.loads(calls[0]["function"]["arguments"]) if calls else {}
            except json.JSONDecodeError:
                arguments = {}
            ok = len(calls) == 1 and calls[0]["function"]["name"] == tool and value in str(arguments.get(key, "")).lower()
            parsed += ok
            content = ""
            expected_any = (expected,) if isinstance(expected, str) else expected
            used = False
            if ok:
                second = post({"messages": [
                    {"role": "user", "content": question},
                    {"role": "assistant", "content": "", "tool_calls": calls},
                    {"role": "tool", "tool_call_id": calls[0]["id"], "content": json.dumps(result)},
                ], "tools": tools, "max_tokens": 1024, **kwargs})
                content = second["choices"][0]["message"].get("content") or ""
                used = any(e.lower() in content.lower() for e in expected_any)
                answered += used
            print(f"{'ok  ' if ok and used else 'FAIL'} tools={offered} thinking={thinking!s:5} "
                  f"{question[:40]!r:44} call {json.dumps([c['function'] for c in calls])[:80]} -> {content[:90]!r}",
                  flush=True)
    print(f"tool rounds: {parsed}/{total} calls parsed, {answered}/{total} answers use the result", flush=True)
    sys.exit(0 if parsed == answered == total else 1)


if TOOL_ROUNDS:
    tool_rounds()

answer = post({"messages": [{"role": "user", "content": "What is 17 * 23? Give the number."}], "max_tokens": 1024})
message = answer["choices"][0]["message"]
reasoning, content = message.get("reasoning_content") or "", message.get("content") or ""
check(
    "thinking on: reasoning_content and content split",
    bool(reasoning) and "391" in content and not any(m in reasoning + content for m in MARKERS),
    f"reasoning {reasoning[:80]!r} | content {content[:80]!r}",
)

answer = post({
    "messages": [{"role": "user", "content": "Name three prime numbers above 100."}],
    "max_tokens": 64, "chat_template_kwargs": {"enable_thinking": False},
})
message = answer["choices"][0]["message"]
check(
    "thinking off: no reasoning_content",
    not message.get("reasoning_content") and bool(message.get("content")),
    repr(message.get("content")),
)

tool_request = {
    "messages": [{"role": "user", "content": "What's the weather in Paris right now?"}],
    "tools": TOOLS, "tool_choice": "auto", "max_tokens": 512,
}
answer = post(tool_request)
choice = answer["choices"][0]
calls = choice["message"].get("tool_calls") or []
try:
    arguments = json.loads(calls[0]["function"]["arguments"]) if calls else {}
except json.JSONDecodeError:
    arguments = {}
check(
    "tool call parsed",
    len(calls) == 1 and calls[0]["function"]["name"] == "get_weather" and "paris" in str(arguments.get("city", "")).lower()
    and choice["finish_reason"] == "tool_calls",
    json.dumps(calls),
)

events = post(tool_request, stream=True)
name, argument_text, finish = "", "", None
for event in events:
    for c in event.get("choices", []):
        for call in (c.get("delta") or {}).get("tool_calls") or []:
            name += (call.get("function") or {}).get("name") or ""
            argument_text += (call.get("function") or {}).get("arguments") or ""
        finish = c.get("finish_reason") or finish
check("tool call streamed", name == "get_weather" and "paris" in argument_text.lower() and finish == "tool_calls",
      f"{name} {argument_text} {finish}")

if calls:
    answer = post({
        "messages": [
            tool_request["messages"][0],
            {"role": "assistant", "content": "", "tool_calls": calls},
            {"role": "tool", "tool_call_id": calls[0]["id"], "content": json.dumps({"temp_c": 14, "sky": "rain"})},
        ],
        "tools": TOOLS, "max_tokens": 512, "chat_template_kwargs": {"enable_thinking": False},
    })
    content = answer["choices"][0]["message"].get("content") or ""
    check("tool result answered", "14" in content, repr(content))

answer = post({
    "messages": [{"role": "user", "content": "Give a JSON object with keys a and b set to 1 and 2."}],
    "response_format": {"type": "json_object"}, "max_tokens": 64, "chat_template_kwargs": {"enable_thinking": False},
})
content = answer["choices"][0]["message"].get("content") or ""
try:
    parsed = json.loads(content)
except json.JSONDecodeError:
    parsed = None
check("JSON mode", parsed == {"a": 1, "b": 2}, repr(content))

answer = post({
    "messages": [{"role": "user", "content": "Say hello in French."}], "max_tokens": 8, "logprobs": True,
    "top_logprobs": 2, "chat_template_kwargs": {"enable_thinking": False},
})
logprobs = (answer["choices"][0].get("logprobs") or {}).get("content") or []
check("logprobs", len(logprobs) > 0 and len(logprobs[0].get("top_logprobs", [])) == 2, json.dumps(logprobs[:1])[:200])

models = json.load(urllib.request.urlopen(BASE + "/v1/models", timeout=30))
check("/v1/models", any(m["id"] == MODEL for m in models["data"]), json.dumps(models)[:200])
print(f"{failures} failures")
sys.exit(1 if failures else 0)
