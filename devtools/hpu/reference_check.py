"""A card's greedy generation against a reference server of the same model (the host CPU), token by token.

    reference_check.py card PORT OUT.json [NEW_TOKENS [STREAMS]]  # against the card's server: generate and record
    reference_check.py reference PORT OUT.json               # against the reference server: score what was recorded
    reference_check.py same A.json B.json                    # two recordings: where their tokens and logprobs part

With STREAMS the prompts are generated that many at a time, so their decode steps share batches; ``same`` against a
one-at-a-time recording then shows whether a request's output depends on what it is batched with.

The card generates NEW_TOKENS greedily for each prompt and records every step's top-20 logprobs (step 0 comes from
its prefill, the rest from decode). The reference then scores prompt + continuation in ONE prefill pass, so it never
decodes: position i is its distribution for the card's i-th token given the card's own earlier tokens. Reported per
prompt and overall: whether the reference's top-1 is the card's token, how many of the top-5 agree, the |logprob
difference| of the card's token, and the largest difference over the reference's top-5 of the logprob below the
top-1's (a logit difference: the API returns no logits, and this one does not depend on the normalizer).
One prompt is longer than the sparse-attention budget (2048 tokens), so top-k selection and a second prefill chunk
take part. Scoring against the card's own port gives the card's decode against its own prefill in the same terms:
the rounding floor a reference is read against.
"""

import concurrent.futures
import json
import statistics
import sys
import urllib.request

TOP = 20
PROMPTS = [
    "<|im_start|>user\nWhat is the capital of France? Answer in one sentence.<|im_end|>\n<|im_start|>assistant\n",
    "<|im_start|>user\nWrite a Python function that checks whether a number is prime.<|im_end|>\n<|im_start|>assistant\n",
    "<|im_start|>user\n用三句话解释为什么天空是蓝色的。<|im_end|>\n<|im_start|>assistant\n",
    "The three laws of thermodynamics are",
    "To compute the derivative of x^3 sin(x), we",
    "<|im_start|>user\n" + " ".join(f"Fact {i}: item{i} is stored in box {i * 7 % 101}." for i in range(260))
    + " Which box stores item42?<|im_end|>\n<|im_start|>assistant\n",
]


def post(port: int, body: dict) -> dict:
    request = urllib.request.Request(
        f"http://127.0.0.1:{port}/generate", data=json.dumps(body).encode(), headers={"Content-Type": "application/json"}
    )
    with urllib.request.urlopen(request, timeout=7200) as response:
        return json.loads(response.read())


def record(port: int, path: str, new_tokens: int, streams: int) -> None:
    def generate(prompt: str) -> dict:
        answer = post(port, {
            "text": prompt, "return_logprob": True, "logprob_start_len": 0, "top_logprobs_num": TOP,
            "sampling_params": {"max_new_tokens": new_tokens, "temperature": 0, "ignore_eos": True},
        })
        meta = answer["meta_info"]
        return {
            "prompt": prompt,
            "text": answer["text"],
            "prompt_ids": [entry[1] for entry in meta["input_token_logprobs"]],
            "output_ids": [entry[1] for entry in meta["output_token_logprobs"]],
            "output_top": [[[entry[0], entry[1]] for entry in step] for step in meta["output_top_logprobs"]],
        }

    with concurrent.futures.ThreadPoolExecutor(max_workers=streams) as pool:
        cases = list(pool.map(generate, PROMPTS))
    for case in cases:
        print(f"{len(case['prompt_ids']):5d} prompt tokens -> {case['text'][:100]!r}", flush=True)
    with open(path, "w") as f:
        json.dump(cases, f)


def same(first_path: str, second_path: str) -> None:
    with open(first_path) as f:
        first = json.load(f)
    with open(second_path) as f:
        second = json.load(f)
    for a, b in zip(first, second):
        parted = next((i for i, (x, y) in enumerate(zip(a["output_ids"], b["output_ids"])) if x != y), None)
        # Logprobs are compared while both runs still decode the same tokens.
        steps = len(a["output_ids"]) if parted is None else parted + 1
        worst = 0.0
        for step_a, step_b in zip(a["output_top"][:steps], b["output_top"][:steps]):
            logprob_b = {token: logprob for logprob, token in step_b}
            worst = max([worst] + [abs(logprob - logprob_b[token]) for logprob, token in step_a[:5] if token in logprob_b])
        print(
            f"{len(a['prompt_ids']):5d}+{len(a['output_ids'])} tokens: "
            f"{'same tokens' if parted is None else f'tokens part at step {parted}'}, "
            f"top-5 |dlogprob| max {worst:.4f} over the first {steps} steps",
            flush=True,
        )


def score(port: int, path: str) -> None:
    with open(path) as f:
        cases = json.load(f)
    all_top1, all_top5, all_chosen, all_error = [], [], [], []
    for case in cases:
        prompt_ids, output_ids = case["prompt_ids"], case["output_ids"]
        meta = post(port, {
            "input_ids": prompt_ids + output_ids, "return_logprob": True, "logprob_start_len": len(prompt_ids) - 1,
            "top_logprobs_num": TOP, "sampling_params": {"max_new_tokens": 1, "temperature": 0},
        })["meta_info"]
        # The entry at logprob_start_len itself is empty; entry 1 + i is the reference's distribution for the card's
        # i-th token given everything before it.
        reference_top = meta["input_top_logprobs"][1 : 1 + len(output_ids)]
        top1, top5, chosen, errors = [], [], [], []
        for token, card_step, reference_step in zip(output_ids, case["output_top"], reference_top):
            card = {entry[1]: entry[0] for entry in card_step}
            reference = {entry[1]: entry[0] for entry in reference_step}
            reference_top5 = [entry[1] for entry in reference_step[:5]]
            top1.append(reference_top5[0] == token)
            top5.append(len({entry[1] for entry in card_step[:5]} & set(reference_top5)))
            if token in reference:
                chosen.append(abs(card[token] - reference[token]))
            # Logprobs below each side's value for the reference's top-1: differences of logits.
            anchor = reference_top5[0]
            if anchor in card:
                errors += [
                    abs((card[t] - card[anchor]) - (reference[t] - reference[anchor]))
                    for t in reference_top5[1:]
                    if t in card
                ]
        first_miss = top1.index(False) if False in top1 else None
        print(
            f"{len(prompt_ids):5d}+{len(output_ids)} tokens {case['prompt'][:32]!r:36s} next token: top-1 "
            f"{'same' if top1[0] else 'DIFFERENT'}, top-5 {top5[0]}/5, |dlogprob| {chosen[0]:.4f}; all steps: top-1 "
            f"{sum(top1)}/{len(top1)} (first miss {first_miss}), top-5 {statistics.mean(top5):.2f}/5, |dlogprob| mean "
            f"{statistics.mean(chosen):.4f} max {max(chosen):.4f}, |dlogit| mean {statistics.mean(errors):.4f} "
            f"max {max(errors):.4f}",
            flush=True,
        )
        all_top1 += top1
        all_top5 += top5
        all_chosen += chosen
        all_error += errors
    print(
        f"card vs reference over {len(all_top1)} tokens: reference top-1 is the card's token {sum(all_top1)}/{len(all_top1)}, "
        f"top-5 overlap mean {statistics.mean(all_top5):.2f}/5, card token |dlogprob| mean {statistics.mean(all_chosen):.4f} "
        f"median {statistics.median(all_chosen):.4f} max {max(all_chosen):.4f}, top-5 |dlogit| mean "
        f"{statistics.mean(all_error):.4f} median {statistics.median(all_error):.4f} max {max(all_error):.4f}",
        flush=True,
    )


def main() -> None:
    mode = sys.argv[1]
    if mode == "card":
        new_tokens = int(sys.argv[4]) if len(sys.argv) > 4 else 32
        record(int(sys.argv[2]), sys.argv[3], new_tokens, int(sys.argv[5]) if len(sys.argv) > 5 else 1)
    elif mode == "reference":
        score(int(sys.argv[2]), sys.argv[3])
    elif mode == "same":
        same(sys.argv[2], sys.argv[3])
    else:
        raise SystemExit(__doc__)


if __name__ == "__main__":
    main()
