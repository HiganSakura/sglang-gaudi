"""Measure true inter-token latency (ITL) of the served C1 decode loop.

``check.py`` reports total wall time divided by output tokens, which folds the
prefill step and the first (compile) step into the same average.  For the
per-step workstreams (the layer capture, the whole-step capture, the scheduler
tail) what matters is the *steady-state* gap between two decoded tokens, so
this probe streams one request and reports each gap separately.

Usage (stdlib only; runs with ``/usr/bin/python3`` on the host):

    /usr/bin/python3 itl_probe.py [--prompt TEXT] [--tokens N] [--url URL]
"""

from __future__ import annotations

import argparse
import json
import time
import urllib.request

# Measured on the served C1 loop: this prompt runs the full 24 tokens instead
# of emitting EOS on the first one, which several natural prompts do.
DEFAULT_PROMPT = "Water is made of hydrogen and"


def stream(url: str, prompt: str, tokens: int) -> list[float]:
    """Return the arrival time of each new token, relative to the request."""
    body = json.dumps(
        {
            "text": prompt,
            "sampling_params": {"temperature": 0.0, "max_new_tokens": tokens},
            "stream": True,
        }
    ).encode()
    request = urllib.request.Request(
        url,
        data=body,
        headers={"Content-Type": "application/json", "Accept": "text/event-stream"},
    )
    started = time.perf_counter()
    arrivals: list[float] = []
    with urllib.request.urlopen(request, timeout=3600) as response:
        for raw in response:
            line = raw.decode("utf-8", "replace").strip()
            if not line.startswith("data:"):
                continue
            payload = line[len("data:") :].strip()
            if payload in ("", "[DONE]"):
                continue
            event = json.loads(payload)
            # SGLang's SSE carries cumulative ``output_ids``; the first
            # decoded token often has an empty ``text`` (the detokenizer emits
            # the raw piece), so key on the ids rather than on the string.
            if event.get("output_ids"):
                arrivals.append(time.perf_counter() - started)
    return arrivals


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--prompt", default=DEFAULT_PROMPT)
    parser.add_argument("--tokens", type=int, default=24)
    parser.add_argument("--url", default="http://127.0.0.1:8031/generate")
    args = parser.parse_args()

    arrivals = stream(args.url, args.prompt, args.tokens)
    print(f"events={len(arrivals)}")
    if len(arrivals) < 2:
        print("generation stopped before a second token; nothing to measure")
        return
    print(f"tokens={len(arrivals)} total={arrivals[-1]:.3f}s")
    gaps = [b - a for a, b in zip(arrivals, arrivals[1:])]
    gaps_sorted = sorted(gaps)
    steady = gaps_sorted[len(gaps) // 4 :]
    print(
        "first-token(prefill)={:.1f}ms  itl: min={:.1f} p25={:.1f} median={:.1f} "
        "p75={:.1f} max={:.1f} ms  (steady mean {:.1f} ms -> {:.1f} tok/s)".format(
            arrivals[0] * 1e3,
            gaps_sorted[0] * 1e3,
            steady[0] * 1e3,
            gaps_sorted[len(gaps) // 2] * 1e3,
            gaps_sorted[(3 * len(gaps)) // 4] * 1e3,
            gaps_sorted[-1] * 1e3,
            sum(steady) / len(steady) * 1e3,
            1e3 / (sum(steady) / len(steady) * 1e3),
        )
    )
    print("gaps_ms=" + " ".join(f"{gap * 1e3:.0f}" for gap in gaps))


if __name__ == "__main__":
    main()
