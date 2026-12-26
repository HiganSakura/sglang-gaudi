"""The teacher-forced quality gate: fixed prompts, a fixed target token, and the target's logprob.

A greedy continuation is a coin flip at a near-tie, so `' Paris.'` three times cannot tell "safe change" from "moved a coin flip"
(SERVING_PERFORMANCE.md 640).  This measures the *margin* instead: for each prompt the prefix is sent with the target appended and
`logprob_start_len` set, so the value returned is the model's log-probability of that exact token - teacher forcing, no sampling.

The prompt set is defined here and its reference values are a JSON file committed beside this script, so a phase gate compares
against a recorded baseline rather than a number in someone's memory.  `--record` writes the baseline; the default mode compares.

    python quality_gate.py --record          # measure and write quality_reference.json
    python quality_gate.py                   # compare against it, exit 1 on a margin breach

The prompt set here is *new*: the set used in SERVING_PERFORMANCE.md 616 was run ad hoc and is not in this checkout, so these are
not the same numbers - the file this writes is a baseline for every phase from here, not a re-run of that one.
"""
from __future__ import annotations

import argparse
import json
import pathlib
import sys

import requests

URL = "http://127.0.0.1:30099/generate"

# (name, prefix, target token).  The target is the token whose logprob is measured, so the prefix must end where the target begins.
CASES = [
    ("capital-of-france", "The capital of France is", " Paris"),
    ("capital-of-japan", "The capital of Japan is", " Tokyo"),
    ("two-plus-two", "Two plus two equals", " four"),
    ("sky-colour", "On a clear day the sky is", " blue"),
    ("largest-planet", "The largest planet in the solar system is", " Jupiter"),
    ("first-president", "The first president of the United States was", " George"),
]

# A breach is a drop of more than this many nats below the recorded reference.
MARGIN_BREACH_NATS = 2.0


SETTLE = {
    "text": (
        "Settle the expert pool before a quality measurement. A freshly booted server holds the experts of whatever request it "
        "answered last, and the routing of a new prompt is then served against a pool that does not hold its experts: the tile "
        "releases what it did not select, the unmatched selections lose their weight, and the measured logprobs fall by up to "
        "three nats on a cold pool against under one on a settled one. This request is only here to make the two states the same "
        "(SERVING_PERFORMANCE.md 660)."
    ),
    "sampling_params": {"max_new_tokens": 8, "temperature": 0.0},
}


def settle(rounds: int = 2) -> None:
    """Run the same long request twice so the pool reaches a repeatable state, then measure."""
    for _ in range(rounds):
        response = requests.post(URL, json=SETTLE, timeout=900)
        response.raise_for_status()


def measure(prefix: str, target: str) -> float:
    payload = {
        "text": prefix + target,
        "sampling_params": {"max_new_tokens": 1, "temperature": 0.0},
        "return_logprob": True,
        "logprob_start_len": 0,
    }
    response = requests.post(URL, json=payload, timeout=900)
    response.raise_for_status()
    body = response.json()
    values = (body.get("meta_info") or {}).get("input_token_logprobs") or []
    if not values:
        raise RuntimeError(f"no input logprobs returned for {prefix!r}")
    # Each entry is [logprob, token_id, ...]; the last input token *is* the target, so its logprob is the teacher-forced value.
    return float(values[-1][0])


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--record", action="store_true", help="write the reference file from this run")
    parser.add_argument(
        "--no-settle",
        action="store_true",
        help="skip the settling requests; only for investigating the pool-state effect itself",
    )
    parser.add_argument("--file", default=str(pathlib.Path(__file__).with_name("quality_reference.json")))
    args = parser.parse_args()

    if not args.no_settle:
        settle()

    measured = {}
    for name, prefix, target in CASES:
        value = measure(prefix, target)
        measured[name] = {"prefix": prefix, "target": target, "logprob": value}
        print(f"{name:20s} {value:8.3f}  {prefix!r} + {target!r}", flush=True)

    if args.record:
        pathlib.Path(args.file).write_text(json.dumps(measured, indent=2, sort_keys=True) + "\n")
        print(f"recorded reference to {args.file}")
        return 0

    reference = json.loads(pathlib.Path(args.file).read_text())
    breached = 0
    for name, entry in measured.items():
        base = reference.get(name, {}).get("logprob")
        if base is None:
            print(f"{name}: no reference value")
            continue
        drop = base - entry["logprob"]
        flag = "BREACH" if drop > MARGIN_BREACH_NATS else "ok"
        if drop > MARGIN_BREACH_NATS:
            breached += 1
        print(f"{name:20s} now {entry['logprob']:8.3f}  was {base:8.3f}  drop {drop:6.3f}  {flag}")
    return 1 if breached else 0


if __name__ == "__main__":
    sys.exit(main())
