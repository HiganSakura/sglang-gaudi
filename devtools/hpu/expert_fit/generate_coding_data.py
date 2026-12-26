#!/usr/bin/env python3
"""Model-generated coding data for refitting the routed experts: the served model writes programming tasks, then solves
them; the conversations are the calibration and distillation text (no external dataset).

    python generate_coding_data.py --port 30099 --out /data/expert_fit/coding.jsonl [--tasks-per-topic 10]

Phase 1 asks, per (topic, language), for distinct specific tasks one per line; phase 2 answers each task. Each output
line: {"task": str, "language": str, "topic": str, "answer": str}. Requests run ``--concurrency`` at a time.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import re
import urllib.request

LANGUAGES = ["Python", "C++", "Rust", "Go", "TypeScript", "Java", "C", "SQL", "Bash"]
TOPICS = [
    "string processing", "parsing and tokenizing", "graph algorithms", "dynamic programming", "concurrency",
    "file and stream I/O", "data structures", "numerical methods", "networking clients and servers",
    "error handling and validation", "testing and test fixtures", "command-line tools", "caching",
    "date and time handling", "bit manipulation", "sorting and searching", "API design", "refactoring legacy code",
    "debugging a given buggy function", "performance optimization",
]


def chat(port: int, messages: list, max_tokens: int, temperature: float) -> str:
    body = json.dumps({
        "model": "default", "messages": messages, "max_tokens": max_tokens, "temperature": temperature,
    }).encode()
    request = urllib.request.Request(
        f"http://127.0.0.1:{port}/v1/chat/completions", data=body, headers={"Content-Type": "application/json"}
    )
    with urllib.request.urlopen(request, timeout=3600) as response:
        return json.loads(response.read())["choices"][0]["message"]["content"]


def tasks_for(port: int, topic: str, language: str, count: int) -> list:
    text = chat(
        port,
        [{"role": "user", "content": (
            f"List {count} distinct, specific, self-contained programming tasks about {topic} in {language}. "
            "One task per line, each a single sentence stating exactly what to implement. No numbering, no extra text."
        )}],
        max_tokens=600,
        temperature=0.8,
    )
    lines = [re.sub(r"^\s*(?:[-*\d.)]+\s*)", "", line).strip() for line in text.splitlines()]
    return [line for line in lines if len(line) > 20][:count]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, default=30099)
    parser.add_argument("--out", required=True)
    parser.add_argument("--tasks-per-topic", type=int, default=10)
    parser.add_argument("--concurrency", type=int, default=16)
    parser.add_argument("--max-tokens", type=int, default=768)
    args = parser.parse_args()

    pairs = [(topic, language) for topic in TOPICS for language in LANGUAGES]
    tasks = []
    with concurrent.futures.ThreadPoolExecutor(args.concurrency) as pool:
        futures = {pool.submit(tasks_for, args.port, t, l, args.tasks_per_topic): (t, l) for t, l in pairs}
        for future in concurrent.futures.as_completed(futures):
            topic, language = futures[future]
            tasks += [(task, topic, language) for task in future.result()]
    print(f"{len(tasks)} tasks from {len(pairs)} (topic, language) pairs", flush=True)

    def solve(item):
        task, topic, language = item
        answer = chat(args.port, [{"role": "user", "content": f"{task} Use {language}."}], args.max_tokens, 0.6)
        return {"task": task, "language": language, "topic": topic, "answer": answer}

    written = 0
    with open(args.out, "w") as out, concurrent.futures.ThreadPoolExecutor(args.concurrency) as pool:
        for record in pool.map(solve, tasks):
            out.write(json.dumps(record) + "\n")
            written += 1
            if written % 100 == 0:
                print(f"{written} / {len(tasks)} answered", flush=True)
    print(f"done: {written} conversations in {args.out}", flush=True)


if __name__ == "__main__":
    main()
