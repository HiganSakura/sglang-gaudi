"""Greedy outputs of six fixed prompts (200 tokens each) from a server, saved as JSON, for comparing configurations.

Usage: serve_greedy_set.py PORT OUT_JSON
"""

import json
import sys
import urllib.request

prompts = [
    "Explain why the sky is blue in three sentences.",
    "Write a Python function that parses a CSV file and computes per-column averages, with comments.",
    "What is the capital of Australia, and why was it chosen?",
    "Write a haiku about autumn rain.",
    "Summarize the causes of World War I in one paragraph.",
    "Implement binary search in Rust and explain its complexity.",
]
port, path = int(sys.argv[1]), sys.argv[2]
out = []
for p in prompts:
    body = json.dumps(
        {
            "model": "default",
            "messages": [{"role": "user", "content": p}],
            "max_tokens": 200,
            "temperature": 0,
            "chat_template_kwargs": {"enable_thinking": False},
        }
    ).encode()
    request = urllib.request.Request(f"http://localhost:{port}/v1/chat/completions", body, {"Content-Type": "application/json"})
    out.append(json.load(urllib.request.urlopen(request, timeout=600))["choices"][0]["message"]["content"])
json.dump(out, open(path, "w"))
print("saved", len(out))
