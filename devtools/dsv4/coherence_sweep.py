"""Replay one fixed prompt list against a served model and diff two servers.

The capture's gate is numerical: the plan asks for "top-1 logits agreement on
3 prompts" (Phase 0) and "parity held on prefill + decode" (Phase 2).  SGLang's
HTTP API returns text, not logits, so the gate is taken through the sampler
instead: with ``temperature=0`` the served token at every step *is* the argmax
of that step's logits, and a prompt list replayed against two server
configurations compares those argmaxes step by step.  That is a weaker check
than logits on the steps where the top-1 margin is tiny, and a stronger one on
the steps where it is not - a divergence is a divergence either way.

It matters because the decode layer capture is not obviously numerics-neutral:
``~/E64`` answered ``2+2=`` with ``4\\n2+合法...\\n2+`` where ``~/E62`` and
``~/E65`` answered ``4\\n2+2=4\\n``, from a change that only moved where
Dynamo's graph breaks fell (``STEP_LATENCY_NOTES.md`` 6.4).  Three prompts was
enough to catch that one; this sweeps more of them, and writes the answers to
JSON so two runs can be compared mechanically rather than by eye.

Usage::

    python -m sglang.srt.hardware_backend.hpu.dsv4.coherence_sweep --out E67.json
    python -m sglang.srt.hardware_backend.hpu.dsv4.coherence_sweep \
        --compare E62.json E67.json

Exit status is 1 when any prompt's answer differs, so it can gate a script.
Standard library only: this is the client half and must run on any host that
can reach the server.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import urllib.error
import urllib.request

# The first three are the ones every earlier run logged, so the sweep stays
# comparable with `~/E54`-`~/E65`; the rest widen the surface (arithmetic,
# recall, code, and continuations that cannot be answered from the prompt's
# surface alone).
PROMPTS: tuple[str, ...] = (
    "2+2=",
    "The capital of France is",
    "Q: 2+2 =\nA:",
    "The capital of Japan is",
    "17 * 3 =",
    "100 - 37 =",
    "The first three prime numbers are",
    "Water is made of hydrogen and",
    "def add(a, b):\n    return a + b\n\nadd(2, 3) =",
    "The chemical symbol for gold is",
    "In Python, a list is",
    "The largest planet in the solar system is",
    "8 // 2 =",
    "The year World War II ended was",
    "import math\nmath.sqrt(144) =",
    "Gravity on Earth accelerates at about",
    "The opposite of hot is",
    "A triangle has how many sides?",
    "The author of Hamlet was",
    "for i in range(3):\n    print(i)\n# prints",
    "The boiling point of water at sea level is",
    "5! =",
    "The speed of light is approximately",
    "Sort these numbers: 3, 1, 2 ->",
)


def post(url: str, text: str, new_tokens: int, timeout: float) -> dict:
    """One greedy completion, as the server's own JSON."""
    request = urllib.request.Request(
        url,
        data=json.dumps(
            {
                "text": text,
                "sampling_params": {"temperature": 0.0, "max_new_tokens": new_tokens},
            }
        ).encode(),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return json.loads(response.read().decode())


def sweep(url: str, new_tokens: int, timeout: float) -> dict:
    """Replay :data:`PROMPTS` and return the answers, keyed by prompt."""
    answers = {}
    for index, prompt in enumerate(PROMPTS, start=1):
        started = time.perf_counter()
        payload = post(url, prompt, new_tokens, timeout)
        elapsed = time.perf_counter() - started
        info = payload["meta_info"]
        completion = max(info.get("completion_tokens", 1), 1)
        answers[prompt] = {
            "text": payload["text"],
            "completion_tokens": info.get("completion_tokens"),
            "seconds": round(elapsed, 3),
            "seconds_per_token": round(elapsed / completion, 3),
        }
        print(
            f"[{index}/{len(PROMPTS)}] {prompt!r} -> {payload['text']!r} "
            f"({answers[prompt]['seconds_per_token']} s/tok)",
            flush=True,
        )
    return answers


def compare(left_path: str, right_path: str) -> int:
    """Diff two sweeps prompt by prompt; 1 when any answer differs."""
    with open(left_path) as handle:
        left = json.load(handle)
    with open(right_path) as handle:
        right = json.load(handle)
    left_answers = left["answers"]
    right_answers = right["answers"]
    missing = set(left_answers) ^ set(right_answers)
    if missing:
        print(f"the sweeps cover different prompts: {sorted(missing)}")
        return 1
    differing = [
        prompt
        for prompt in PROMPTS
        if left_answers[prompt]["text"] != right_answers[prompt]["text"]
    ]
    for prompt in PROMPTS:
        mark = "  " if prompt not in differing else "!!"
        print(
            f"{mark} {prompt!r}\n"
            f"     {left_path}: {left_answers[prompt]['text']!r}\n"
            f"     {right_path}: {right_answers[prompt]['text']!r}"
        )
    print(
        f"\n{len(PROMPTS) - len(differing)}/{len(PROMPTS)} prompts agree; "
        f"{len(differing)} differ"
    )
    if differing:
        return 1
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://127.0.0.1:8031/generate")
    parser.add_argument("--out", help="write this sweep's answers here, as JSON")
    parser.add_argument("--label", default="", help="free-form tag stored in --out")
    parser.add_argument("--new-tokens", type=int, default=8)
    parser.add_argument("--timeout", type=float, default=3600.0)
    parser.add_argument(
        "--compare",
        nargs=2,
        metavar=("LEFT", "RIGHT"),
        help="diff two --out files instead of running a sweep",
    )
    args = parser.parse_args(argv)

    if args.compare:
        return compare(*args.compare)
    if not args.out:
        parser.error("--out is required for a sweep (or use --compare)")

    answers = sweep(args.url, args.new_tokens, args.timeout)
    with open(args.out, "w") as handle:
        json.dump(
            {
                "label": args.label,
                "url": args.url,
                "new_tokens": args.new_tokens,
                "answers": answers,
            },
            handle,
            indent=2,
            sort_keys=True,
        )
    print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
