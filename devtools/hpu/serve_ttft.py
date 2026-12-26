"""Time to first token for a long prompt (prefill latency): streamed, greedy, three runs.

Usage: serve_ttft.py PORT PROMPT_WORDS [--shared-prefix | --multi-turn]
Each run's prompt starts with its run number, so no run reuses another's prefix. With --shared-prefix the run number
moves to the end of the prompt: run 0 is cold and runs 1-2 can reuse its prefix (a prefix-cache hit). With
--multi-turn run 0 is the first turn of a chat and each later run is the next turn (the previous prompt, its 32-token
answer and a new question).
"""

import json
import sys
import time
import urllib.request

port, words = int(sys.argv[1]), int(sys.argv[2])
mode = sys.argv[3] if len(sys.argv) > 3 else ""
filler = " ".join(f"item{i} is followed by item{i + 1}." for i in range(words // 6))
messages = []
for run in range(3):
    if mode == "--multi-turn":
        messages.append({"role": "user", "content": f"{filler} What comes after item7?" if run == 0 else f"And after item{run * 11}?"})
    elif mode == "--shared-prefix":
        messages = [{"role": "user", "content": f"{filler} Run {run}: what comes after item7?"}]
    else:
        messages = [{"role": "user", "content": f"Run {run}. {filler} What comes after item7?"}]
    body = json.dumps(
        {
            "model": "default",
            "messages": messages,
            "max_tokens": 32 if mode == "--multi-turn" else 1,
            "temperature": 0,
            "stream": True,
            "chat_template_kwargs": {"enable_thinking": False},
        }
    ).encode()
    start = time.time()
    first, answer = None, ""
    request = urllib.request.Request(f"http://localhost:{port}/v1/chat/completions", body, {"Content-Type": "application/json"})
    with urllib.request.urlopen(request, timeout=1200) as r:
        for line in r:
            if not line.startswith(b"data:") or line.strip() == b"data: [DONE]":
                continue
            choices = json.loads(line[5:]).get("choices") or [{}]
            content = choices[0].get("delta", {}).get("content")
            if content:
                first = first or time.time()
                answer += content
                if mode != "--multi-turn":
                    break
    print(f"run {run}: first token after {first - start:.2f} s")
    if mode == "--multi-turn":
        messages.append({"role": "assistant", "content": answer})
