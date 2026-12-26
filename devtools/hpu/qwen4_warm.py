"""Record every decode program of a Qwen4 server on Gaudi before it takes traffic.

    qwen4_warm.py PORT STREAMS [--long-tokens N [N ...]]

A decode program is recorded at the first step of each (batch size, request-table width) and stalls that step for
10-30 s (``Qwen4ExpModel._replay_decode``, ``HPUQwenSparseAttnBackend.decode_width``). This drives batch sizes 1..STREAMS
at the narrow width with short requests; for each ``--long-tokens`` length (a prompt past a width: 34000 for the 256K
table, 263000 for the 1M one) it then keeps one long request decoding and adds short ones one at a time, so batch
sizes 1..STREAMS also run at that wider width.
Exits non-zero when a request fails. The warm-up streams ask for 8000 tokens: the scheduler reserves KV for a request's
max_tokens, so a larger ask queues the later streams instead of batching them.
"""

from __future__ import annotations

import argparse
import http.client
import json
import sys
import threading
import time

FILLER = "the quick brown fox jumps over the lazy dog. "  # 10 tokens


class Stream:
    """A streaming greedy chat request, open until :meth:`close` (closing the connection aborts it on the server)."""

    def __init__(self, port: int, text: str, max_tokens: int):
        self.tokens = 0
        self.error: str | None = None
        self.done = False
        self._conn = http.client.HTTPConnection("127.0.0.1", port, timeout=1800)
        body = {
            "model": "default", "stream": True, "max_tokens": max_tokens, "temperature": 0, "ignore_eos": True,
            "chat_template_kwargs": {"enable_thinking": False}, "messages": [{"role": "user", "content": text}],
        }
        self._thread = threading.Thread(target=self._run, args=(json.dumps(body),), daemon=True)
        self._thread.start()

    def _run(self, body: str) -> None:
        try:
            self._conn.request("POST", "/v1/chat/completions", body, {"Content-Type": "application/json"})
            response = self._conn.getresponse()
            if response.status != 200:
                self.error = f"HTTP {response.status}: {response.read()[:200]!r}"
                return
            for line in response:
                if line.startswith(b"data: {"):
                    if b'"content"' in line:
                        self.tokens += 1
                elif line.startswith(b"data: [DONE]"):
                    break
        except Exception as error:  # a closed connection ends the stream too
            if not self.done:
                self.error = repr(error)
        finally:
            self.done = True

    def wait_tokens(self, count: int, timeout: float) -> None:
        deadline = time.time() + timeout
        while self.tokens < count:
            if self.error:
                raise RuntimeError(self.error)
            if self.done:
                raise RuntimeError(f"stream ended after {self.tokens} tokens")
            if time.time() > deadline:
                raise RuntimeError(f"{self.tokens} of {count} tokens after {timeout:.0f} s")
            time.sleep(0.2)

    def close(self) -> None:
        self.done = True
        self._conn.close()


def short_batches(port: int, streams: int) -> None:
    for size in range(1, streams + 1):
        started = time.time()
        batch = [Stream(port, f"Write a detailed essay about topic number {i}: the history of bridges.", 32) for i in range(size)]
        for stream in batch:
            stream._thread.join()
            if stream.error:
                raise RuntimeError(stream.error)
        print(f"narrow width, up to {size} streams: {time.time() - started:.1f} s", flush=True)


def long_batches(port: int, streams: int, long_tokens: int) -> None:
    started = time.time()
    long = Stream(port, "Background: " + FILLER * (long_tokens // 10) + "Summarize the background.", 8000)
    opened = [long]
    try:
        long.wait_tokens(4, 1800)
        print(f"{long_tokens}-token width, 1 stream: {time.time() - started:.1f} s (prefill included)", flush=True)
        for size in range(2, streams + 1):
            started = time.time()
            stream = Stream(port, f"Write a detailed essay about topic number {size}: the history of bridges.", 8000)
            opened.append(stream)
            stream.wait_tokens(4, 600)
            print(f"{long_tokens}-token width, {size} streams: {time.time() - started:.1f} s", flush=True)
        if long.error:
            raise RuntimeError(long.error)
    finally:
        for stream in opened:
            stream.close()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("port", type=int)
    parser.add_argument("streams", type=int)
    parser.add_argument(
        "--long-tokens", type=int, nargs="+", default=[], help="prompts this long record the widths past 32768"
    )
    args = parser.parse_args()
    try:
        short_batches(args.port, args.streams)
        for long_tokens in args.long_tokens:
            long_batches(args.port, args.streams, long_tokens)
    except RuntimeError as error:
        print(f"warm-up failed: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
