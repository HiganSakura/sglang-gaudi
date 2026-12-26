"""Score the decode path against prefill: what the quality gate (prefill logprobs) cannot see.

Each prompt is generated greedily; decode computes the logprob of every token it emits. The same prompt plus its
continuation is then scored by one prefill pass (logprobs from ``len(prompt)``, so the continuation is recomputed, not
read from the decoded KV). Per token: |decode logprob - prefill logprob|, and whether prefill's top-1 is the token decode
chose. A change confined to decode leaves prefill as the reference; one that widens the gap is a decode error, one that
only changes the text is the model's sensitivity to rounding. The first emitted token comes from prefill and is skipped.

usage: python decode_check.py PORT [STREAMS] [NEW_TOKENS]
"""

import json
import statistics
import sys
import threading
import urllib.request

PROMPTS = [
    "The history of the Roman Empire",
    "Explain how a transformer language model works.",
    "Once upon a time, in a small fishing village,",
    "Write a Python function that checks whether a number is prime.",
    "The three laws of thermodynamics are",
    "Dear hiring manager, I am writing to apply for",
    "Photosynthesis is the process by which",
    "The best way to learn a new language is",
    "In 1969, the Apollo 11 mission",
    "A recipe for a simple tomato soup:",
    "The difference between TCP and UDP is",
    "Q: What is the capital of Australia?\nA:",
    "The French Revolution began in",
    "Here is a short poem about the sea:\n",
    "To compute the derivative of x^3 sin(x), we",
    "The main causes of the First World War were",
]


def post(port: int, body: dict) -> dict:
    req = urllib.request.Request(f"http://127.0.0.1:{port}/generate", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=3600) as response:
        return json.loads(response.read())


def decode(port: int, prompt: str, new_tokens: int) -> tuple[list[int], list[int], list[float]]:
    meta = post(port, {"text": prompt, "return_logprob": True, "logprob_start_len": 0,
                       "sampling_params": {"max_new_tokens": new_tokens, "temperature": 0, "ignore_eos": True}})["meta_info"]
    prompt_ids = [entry[1] for entry in meta["input_token_logprobs"]]
    return prompt_ids, [entry[1] for entry in meta["output_token_logprobs"]], [entry[0] for entry in meta["output_token_logprobs"]]


def rescore(port: int, prompt_ids: list[int], output_ids: list[int]) -> tuple[list[float], list[int]]:
    meta = post(port, {"input_ids": prompt_ids + output_ids, "return_logprob": True,
                       "logprob_start_len": len(prompt_ids), "top_logprobs_num": 1,
                       "sampling_params": {"max_new_tokens": 1, "temperature": 0}})["meta_info"]
    # Entry i scores token len(prompt_ids) + i given everything before it.
    scored = meta["input_token_logprobs"][: len(output_ids)]
    tops = meta["input_top_logprobs"][: len(output_ids)]
    return [entry[0] for entry in scored], [top[0][1] if top else -1 for top in tops]


def run_parallel(function, items):
    results = [None] * len(items)

    def work(index):
        results[index] = function(*items[index])

    threads = [threading.Thread(target=work, args=(i,)) for i in range(len(items))]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    return results


def main() -> None:
    port = int(sys.argv[1])
    streams = int(sys.argv[2]) if len(sys.argv) > 2 else 8
    new_tokens = int(sys.argv[3]) if len(sys.argv) > 3 else 96
    differences, agreements = [], []
    for start in range(0, len(PROMPTS), streams):
        batch = PROMPTS[start : start + streams]
        decoded = run_parallel(decode, [(port, prompt, new_tokens) for prompt in batch])
        for prompt, (prompt_ids, output_ids, decode_logprobs) in zip(batch, decoded):
            prefill_logprobs, prefill_top = rescore(port, prompt_ids, output_ids)
            pairs = list(zip(decode_logprobs, prefill_logprobs, prefill_top, output_ids))[1:]
            difference = [abs(d - p) for d, p, _, _ in pairs if d is not None and p is not None]
            agreement = [top == token for _, _, top, token in pairs]
            differences += difference
            agreements += agreement
            print(f"{prompt[:28]!r:32s} |dlogprob| mean {statistics.mean(difference):.4f} max {max(difference):.3f}"
                  f"  top-1 {100 * sum(agreement) / len(agreement):5.1f}%", flush=True)
    print(f"decode vs prefill over {len(differences)} tokens at {streams} streams: |dlogprob| mean "
          f"{statistics.mean(differences):.4f} median {statistics.median(differences):.4f} max {max(differences):.3f}; "
          f"prefill top-1 agrees {100 * sum(agreements) / len(agreements):.1f}%", flush=True)


if __name__ == "__main__":
    main()
