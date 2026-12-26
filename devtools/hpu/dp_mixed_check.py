"""DP attention: a decoding request must not change when other ranks prefill beside it.

    python3 devtools/hpu/dp_mixed_check.py PORT

Runs one greedy request alone, then again while two more requests arrive mid-decode (each lands on another DP rank, so
the first request's steps include decodes beside a prefill and all-decode steps with other rows). Exits 1 if its tokens
change.  Its logprobs may move by a few BF16 ulps: a decode beside a prefill runs the eager layer loop, not the step
program.
"""

from __future__ import annotations

import json
import sys
import threading
import time
import urllib.request

PORT = int(sys.argv[1])
MAIN = "The history of the Roman Empire"
OTHERS = ("Write a short poem about the moon at night.", "Explain how a steam engine works in detail.")


def generate(text: str, tokens: int) -> dict:
    body = json.dumps(
        {"text": text, "sampling_params": {"max_new_tokens": tokens, "temperature": 0}, "return_logprob": True}
    ).encode()
    request = urllib.request.Request(
        f"http://127.0.0.1:{PORT}/generate", data=body, headers={"Content-Type": "application/json"}
    )
    with urllib.request.urlopen(request, timeout=600) as response:
        return json.load(response)


def tokens_of(result: dict) -> tuple[list[int], list[float]]:
    pairs = result["meta_info"]["output_token_logprobs"]
    return [p[1] for p in pairs], [p[0] for p in pairs]


alone = tokens_of(generate(MAIN, 32))
# Requests rotate over the ranks, so these two land beside the main one rather than on its rank.
results: dict[str, dict] = {}
main = threading.Thread(target=lambda: results.__setitem__("main", generate(MAIN, 32)))
main.start()
time.sleep(1.0)
others = [threading.Thread(target=lambda t=t: results.__setitem__(t, generate(t, 16))) for t in OTHERS]
for thread in others:
    thread.start()
    time.sleep(0.5)
for thread in [main, *others]:
    thread.join()

mixed = tokens_of(results["main"])
same = alone[0] == mixed[0]
first = next((i for i, (a, b) in enumerate(zip(alone[0], mixed[0])) if a != b), None)
common = len(alone[0]) if first is None else first
deviation = max((abs(a - b) for a, b in zip(alone[1][:common], mixed[1][:common])), default=0.0)
print(f"alone vs beside others: {'same tokens' if same else f'diverge at {first}'}, max |dlogprob| {deviation:.4f}")
for text in OTHERS:
    print(f"other: {len(tokens_of(results[text])[0])} tokens")
sys.exit(0 if same else 1)
