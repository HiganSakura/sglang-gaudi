"""Teacher-forced perplexity and top-1 agreement over fixed passages, against a recorded reference.

``quality_gate.py`` scores six single tokens, which a changed weight format can pass while degrading every other token. This
scores every token of a few passages of different kinds (prose, code, arithmetic, a list, dialogue), which is the measure
weight-quantization work reports: the perplexity ratio against the reference, and how often the most likely next token is
the reference's.

    python expert_quality.py --record          # write expert_quality_reference.json from the running server
    python expert_quality.py                   # compare against it
"""
from __future__ import annotations

import argparse
import json
import math
import pathlib
import sys

import requests

URL = "http://127.0.0.1:30099/generate"

PASSAGES = {
    "prose": (
        "The lighthouse keeper had kept the same routine for thirty years. Every evening, an hour before sunset, he climbed "
        "the hundred and twelve steps of the tower, trimmed the wick, polished the great lens until it shone, and wrote the "
        "weather into the logbook in a small, careful hand. Ships no longer needed him; the harbour had installed an automatic "
        "beacon the year his daughter left for university, and the inspector who came each spring said so plainly. Still he "
        "climbed. He told himself it was because the beacon failed in fog, which it sometimes did, but the truth was simpler: "
        "the tower was where he could see the whole coast at once, the fishing boats coming home in a loose line, the gulls "
        "settling on the breakwater, the lights of the town coming on one by one as if someone were counting them. On the "
        "night of the storm the power went out across the whole peninsula. The beacon went dark with everything else, and "
        "for the first time in years the old lamp was the only light on the coast."
    ),
    "code": (
        "def merge_intervals(intervals):\n"
        "    \"\"\"Merge overlapping closed intervals and return them sorted by start.\"\"\"\n"
        "    if not intervals:\n"
        "        return []\n"
        "    ordered = sorted(intervals, key=lambda pair: pair[0])\n"
        "    merged = [list(ordered[0])]\n"
        "    for start, end in ordered[1:]:\n"
        "        last = merged[-1]\n"
        "        if start <= last[1]:\n"
        "            last[1] = max(last[1], end)\n"
        "        else:\n"
        "            merged.append([start, end])\n"
        "    return [tuple(pair) for pair in merged]\n\n\n"
        "def binary_search(values, target):\n"
        "    low, high = 0, len(values) - 1\n"
        "    while low <= high:\n"
        "        middle = (low + high) // 2\n"
        "        if values[middle] == target:\n"
        "            return middle\n"
        "        if values[middle] < target:\n"
        "            low = middle + 1\n"
        "        else:\n"
        "            high = middle - 1\n"
        "    return -1\n\n\n"
        "if __name__ == \"__main__\":\n"
        "    print(merge_intervals([(1, 3), (2, 6), (8, 10), (15, 18)]))\n"
        "    print(binary_search([1, 3, 5, 7, 9, 11], 7))\n"
    ),
    "arithmetic": (
        "Question: A train leaves the station at 9:15 and travels at 80 kilometres per hour. A second train leaves the same "
        "station at 10:00 on the same track and travels at 100 kilometres per hour. At what time does the second train catch "
        "the first?\nAnswer: By 10:00 the first train has travelled for 45 minutes, which is 0.75 hours, so it is 80 x 0.75 = "
        "60 kilometres ahead. The second train closes the gap at 100 - 80 = 20 kilometres per hour. Closing 60 kilometres at "
        "20 kilometres per hour takes 60 / 20 = 3 hours. So the second train catches the first at 10:00 + 3 hours = 13:00, "
        "that is, 1:00 in the afternoon, 300 kilometres from the station.\n\nQuestion: What is the sum of the first 50 odd "
        "numbers?\nAnswer: The first n odd numbers sum to n squared, because 1 = 1, 1 + 3 = 4, 1 + 3 + 5 = 9, and each new odd "
        "number 2n - 1 extends an (n - 1) by (n - 1) square to an n by n square. So the sum of the first 50 odd numbers is "
        "50 x 50 = 2500."
    ),
    "facts": (
        "The planets of the solar system, in order of their distance from the Sun, are Mercury, Venus, Earth, Mars, Jupiter, "
        "Saturn, Uranus and Neptune. Mercury is the smallest and has no moons. Venus is the hottest, because its thick carbon "
        "dioxide atmosphere traps heat. Earth is the only planet known to support life, and its one moon is the fifth largest "
        "in the solar system. Mars is red because of iron oxide on its surface, and has two small moons, Phobos and Deimos. "
        "Jupiter is the largest planet, more than twice as massive as all the others combined, and its Great Red Spot is a "
        "storm larger than Earth. Saturn is known for its rings, made mostly of ice. Uranus rotates on its side, and Neptune, "
        "the windiest planet, was the first to be found by mathematical prediction rather than by observation."
    ),
    "dialogue": (
        "User: Can you explain what a hash table is, briefly?\nAssistant: A hash table stores key-value pairs in an array. "
        "To insert a pair, it runs the key through a hash function, which turns the key into an index, and stores the value "
        "at that index. To look a key up, it hashes the key again and goes straight to the same index, so lookups take "
        "constant time on average. Two keys can hash to the same index, which is called a collision; common fixes are to "
        "keep a small list at each index or to probe for the next free slot.\nUser: Why does it slow down when it gets full?"
        "\nAssistant: As the table fills, collisions become more frequent, so more lookups have to walk a list or probe "
        "several slots. That is why most implementations resize the array, usually doubling it, once the fraction of used "
        "slots passes a threshold such as 0.75, and then reinsert every key."
    ),
}


def score(text: str) -> list[dict]:
    """Every token's teacher-forced logprob and the top token at its position."""
    payload = {
        "text": text,
        "sampling_params": {"max_new_tokens": 1, "temperature": 0.0},
        "return_logprob": True,
        "logprob_start_len": 0,
        "top_logprobs_num": 1,
    }
    response = requests.post(URL, json=payload, timeout=900)
    response.raise_for_status()
    info = response.json()["meta_info"]
    values, tops = info["input_token_logprobs"], info["input_top_logprobs"]
    # The first token has no prediction.
    return [
        {"token": int(value[1]), "logprob": float(value[0]), "top": int(top[0][1])}
        for value, top in zip(values[1:], tops[1:])
    ]


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--record", action="store_true", help="write the reference file from this run")
    parser.add_argument("--file", default=str(pathlib.Path(__file__).with_name("expert_quality_reference.json")))
    args = parser.parse_args()

    measured = {name: score(text) for name, text in PASSAGES.items()}
    if args.record:
        pathlib.Path(args.file).write_text(json.dumps(measured) + "\n")
        for name, tokens in measured.items():
            nll = -sum(token["logprob"] for token in tokens) / len(tokens)
            print(f"{name:12s} {len(tokens):4d} tokens  ppl {math.exp(nll):7.3f}")
        print(f"recorded reference to {args.file}")
        return 0

    reference = json.loads(pathlib.Path(args.file).read_text())
    totals = {"nll": 0.0, "reference_nll": 0.0, "agree": 0, "tokens": 0}
    for name, tokens in measured.items():
        base = reference[name]
        if [token["token"] for token in tokens] != [token["token"] for token in base]:
            raise RuntimeError(f"{name}: the tokenization differs from the reference's")
        nll = -sum(token["logprob"] for token in tokens) / len(tokens)
        reference_nll = -sum(token["logprob"] for token in base) / len(base)
        agree = sum(token["top"] == old["top"] for token, old in zip(tokens, base))
        print(
            f"{name:12s} ppl {math.exp(nll):7.3f}  was {math.exp(reference_nll):7.3f}  "
            f"ratio {math.exp(nll - reference_nll):6.3f}  top-1 agreement {agree / len(tokens):6.1%}"
        )
        totals["nll"] -= sum(token["logprob"] for token in tokens)
        totals["reference_nll"] -= sum(token["logprob"] for token in base)
        totals["agree"] += agree
        totals["tokens"] += len(tokens)
    ratio = math.exp((totals["nll"] - totals["reference_nll"]) / totals["tokens"])
    print(f"{'all':12s} {totals['tokens']} tokens  perplexity ratio {ratio:6.3f}  top-1 agreement {totals['agree'] / totals['tokens']:6.1%}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
