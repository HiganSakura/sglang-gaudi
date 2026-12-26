"""Build every decode step program of a multi-card DeepSeek-V4.1 server ahead of serving.

A step program is recorded the first time its variant runs and saved under the checkpoint's rank cache
(``dsv4/program_store.py``); a later boot of the same code loads it instead of compiling. This drives a running server
through every variant serving can reach, so the compile happens here and not on a user's first requests: each row
bucket a card pads to (``geometry.DECODE_ROW_BUCKETS``, filled by that many concurrent streams a card) at each search
bucket (prompts long enough to reach it), each long enough to be recorded and saved.

usage: python dsv41_build_programs.py PORT CARDS [PROMPT_TOKENS ...]
       (default prompt lengths 16, 600, 1100, 2600: search buckets 512, 1024, 2048, 4096)
"""

import json
import sys
import threading
import time
import urllib.request

ROW_BUCKETS = (1, 2, 4, 6)
# Recorded until two consecutive steps agree (up to 8), then built and saved: generous for every rank to get there.
NEW_TOKENS = 24
WORDS = "river stone garden lamp window market bridge harvest winter letter quiet copper meadow signal harbor".split()


def request(port: int, text: str) -> None:
    body = json.dumps({"text": text, "sampling_params": {"max_new_tokens": NEW_TOKENS, "temperature": 0,
                                                         "ignore_eos": True}}).encode()
    req = urllib.request.Request(f"http://127.0.0.1:{port}/generate", data=body,
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=3600) as response:
        response.read()


def prompt(tokens: int, index: int) -> str:
    # ~1.3 tokens a word for this vocabulary; distinct per stream so no prefix is shared.
    words = [WORDS[(index * 7 + i) % len(WORDS)] for i in range(max(1, int(tokens / 1.3)))]
    return f"{index}: " + " ".join(words)


def main() -> None:
    port, cards = int(sys.argv[1]), int(sys.argv[2])
    lengths = [int(value) for value in sys.argv[3:]] or [16, 600, 1100, 2600]
    for length in lengths:
        for rows in ROW_BUCKETS:
            streams = rows * cards
            started = time.perf_counter()
            threads = [threading.Thread(target=request, args=(port, prompt(length, i))) for i in range(streams)]
            for thread in threads:
                thread.start()
            for thread in threads:
                thread.join()
            print(f"prompt ~{length} tokens, {rows} rows a card ({streams} streams): {time.perf_counter() - started:.0f} s",
                  flush=True)


if __name__ == "__main__":
    main()
