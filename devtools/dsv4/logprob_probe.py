"""Measure how far a served decode step's *logits* are from another boot's.

``coherence_sweep.py`` compares served text, so it can only say *that* a capture
diverges from eager - not by how much, and not whether the divergence is a
rounding on a near-tie or a materially different computation.  SGLang's HTTP
API does expose the number the sampler saw: with ``return_logprob`` and
``top_logprobs_num`` the response carries the greedy token's log-probability and
the runner-up candidates at every step, and the first step is computed by the
prefill path while every step after it is a decode step.

That splits the question in two.  The *gap* between the top-1 and top-2
candidate decides whether a flip is even possible, and the *drift* of the top-1
log-probability between two boots, at the same position, measures the capture's
numeric error directly.  A drift far below the gap means the capture is fine and
the flip is a coin-toss on a tie; a drift of the same order as the gap means
something in the captured graph is genuinely different.

Usage::

    python -m sglang.srt.hardware_backend.hpu.dsv4.logprob_probe --out cap.json
    python -m sglang.srt.hardware_backend.hpu.dsv4.logprob_probe \
        --compare eager.json cap.json

Standard library only, like the sweep: this half runs on any host that can
reach the server.
"""

from __future__ import annotations

import argparse
import json
import urllib.request

# The prompt the capture is known to flip (`STEP_LATENCY_NOTES.md` 6.4) and a
# control that both configurations answer identically.
PROMPTS: tuple[str, ...] = ("8 // 2 =", "2+2=")
TOP_K = 5


def one(url: str, prompt: str, new_tokens: int, timeout: float) -> dict:
    """Replay one prompt greedily and keep the sampler's own numbers."""
    body = json.dumps(
        {
            "text": prompt,
            "sampling_params": {"temperature": 0.0, "max_new_tokens": new_tokens},
            "return_logprob": True,
            "top_logprobs_num": TOP_K,
        }
    ).encode()
    request = urllib.request.Request(
        url, data=body, headers={"Content-Type": "application/json"}
    )
    with urllib.request.urlopen(request, timeout=timeout) as response:
        answer = json.loads(response.read().decode())
    info = answer["meta_info"]
    return {
        "prompt": prompt,
        "text": answer["text"],
        "steps": info.get("output_token_logprobs") or [],
        "top": info.get("output_top_logprobs") or [],
    }


def _gap(step: int, record: dict) -> float:
    """How far the greedy token is ahead of its runner-up at this step."""
    candidates = record["top"][step] if step < len(record["top"]) else []
    values = sorted((candidate[0] for candidate in candidates), reverse=True)
    return values[0] - values[1] if len(values) > 1 else float("inf")


def sweep(url: str, new_tokens: int, timeout: float) -> list[dict]:
    return [one(url, prompt, new_tokens, timeout) for prompt in PROMPTS]


def compare(left_path: str, right_path: str) -> int:
    with open(left_path) as handle:
        left = json.load(handle)
    with open(right_path) as handle:
        right = json.load(handle)
    left_runs = {record["prompt"]: record for record in left["runs"]}
    right_runs = {record["prompt"]: record for record in right["runs"]}
    drifted = 0
    for prompt, before in left_runs.items():
        after = right_runs.get(prompt)
        if after is None:
            print(f"{prompt!r}: missing from {right_path}")
            continue
        print(f"{prompt!r}  {left.get('label', '?')} -> {right.get('label', '?')}")
        print(f"  text  {before['text']!r}\n     -> {after['text']!r}")
        print("  step  logprob(left)  logprob(right)  drift      top1-top2(left)")
        for step, entry in enumerate(before["steps"]):
            if step >= len(after["steps"]):
                break
            logprob = entry[0]
            other = after["steps"][step][0]
            drift = abs(logprob - other)
            gap = _gap(step, before)
            drifted += drift > 1e-3
            print(
                f"  {step:>4}  {logprob:>13.5f}  {other:>14.5f}  {drift:>9.5f}  "
                f"{gap:>12.5f}"
            )
    print(f"\nsteps with drift > 1e-3: {drifted}")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://127.0.0.1:8031/generate")
    parser.add_argument("--out", help="write this run's log-probs here, as JSON")
    parser.add_argument("--label", default="", help="free-form tag stored in --out")
    parser.add_argument("--new-tokens", type=int, default=8)
    parser.add_argument("--timeout", type=float, default=3600.0)
    parser.add_argument(
        "--compare",
        nargs=2,
        metavar=("LEFT", "RIGHT"),
        help="diff two --out files instead of probing a server",
    )
    args = parser.parse_args(argv)

    if args.compare:
        return compare(*args.compare)
    if not args.out:
        parser.error("--out is required for a probe (or use --compare)")

    runs = sweep(args.url, args.new_tokens, args.timeout)
    with open(args.out, "w") as handle:
        json.dump(
            {"label": args.label, "url": args.url, "runs": runs},
            handle,
            indent=2,
            sort_keys=True,
        )
    for run in runs:
        print(f"{run['prompt']!r} -> {run['text']!r}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
