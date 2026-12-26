"""Greedy runs of serve_greedy_set's prompts with top-2 logprobs, saved; with two saved runs, where they first part
and how close the top two were there in each (a divergence at a near tie is rounding, a wide gap is a bug).

    serve_tie_check.py save PORT OUT_JSON
    serve_tie_check.py compare A_JSON B_JSON
"""

import json
import sys
import urllib.request

PROMPTS = [
    "Explain why the sky is blue in three sentences.",
    "Write a Python function that parses a CSV file and computes per-column averages, with comments.",
    "What is the capital of Australia, and why was it chosen?",
    "Write a haiku about autumn rain.",
    "Summarize the causes of World War I in one paragraph.",
    "Implement binary search in Rust and explain its complexity.",
]


def save(port: int, path: str) -> None:
    out = []
    for prompt in PROMPTS:
        body = json.dumps(
            {
                "model": "default",
                "messages": [{"role": "user", "content": prompt}],
                "max_tokens": 200,
                "temperature": 0,
                "logprobs": True,
                "top_logprobs": 2,
                "chat_template_kwargs": {"enable_thinking": False},
            }
        ).encode()
        request = urllib.request.Request(
            f"http://127.0.0.1:{port}/v1/chat/completions", body, {"Content-Type": "application/json"}
        )
        with urllib.request.urlopen(request, timeout=1800) as response:
            content = json.loads(response.read())["choices"][0]["logprobs"]["content"]
        out.append([[t["token"], [(c["token"], c["logprob"]) for c in t["top_logprobs"]]] for t in content])
    json.dump(out, open(path, "w"))
    print(f"saved {len(out)}")


def compare(a_path: str, b_path: str) -> None:
    for index, (a, b) in enumerate(zip(json.load(open(a_path)), json.load(open(b_path)))):
        first = next((i for i, (x, y) in enumerate(zip(a, b)) if x[0] != y[0]), None)
        if first is None:
            print(f"{index}: identical ({len(a)} tokens)")
            continue
        gap = lambda run: run[first][1][0][1] - run[first][1][1][1] if len(run[first][1]) > 1 else float("nan")
        print(
            f"{index}: part at token {first}: {a[first][0]!r} vs {b[first][0]!r}; top-2 gap {gap(a):.3f} / {gap(b):.3f}"
        )


if __name__ == "__main__":
    if sys.argv[1] == "save":
        save(int(sys.argv[2]), sys.argv[3])
    else:
        compare(sys.argv[2], sys.argv[3])
