"""MTP acceptance of a speculative Qwen4 server on real prompts (chat, code, Chinese), greedy and sampled.

Sends each prompt through /generate (the chat template applied here) and reads the server's per-request speculative
counters (meta_info spec_*). Prints, per prompt type and sampling mode: accepted drafts per verify, accept rate per
drafted token, tokens per verify (accept length), and decode tok/s of the request.

    python qwen4_mtp_accept.py --port 30401 --model /data/Qwen4-35B-A3B-abliterated-fp8 [--max-tokens 256]
"""

import argparse
import concurrent.futures
import json
import time
import urllib.request

PROMPTS = {
    "chat": [
        "What are three good habits for staying focused while working from home?",
        "Explain the difference between weather and climate to a ten-year-old.",
        "I have chicken, rice, spinach and garlic. Suggest a dinner and how to cook it.",
        "Write a short, friendly email asking my landlord to fix a leaking kitchen tap.",
        "Summarize the causes of the First World War in one paragraph.",
        "What should I pack for a three-day hiking trip in autumn?",
    ],
    "code": [
        "Write a Python function that returns the n-th Fibonacci number iteratively, with a docstring and tests.",
        "Implement a thread-safe LRU cache class in Python with get and put methods.",
        "Write a Rust function that parses a line like 'key=value' into a (String, String) tuple, with error handling.",
        "Write a SQL query that finds the top 5 customers by total order amount in the last 30 days, given tables "
        "customers(id, name) and orders(id, customer_id, amount, created_at).",
        "Write a bash script that finds every .log file over 100 MB under /var and gzips it.",
        "Write a JavaScript debounce function and show how to use it on a search input.",
    ],
    "chinese": [
        "请用三段话介绍一下长城的历史。",
        "帮我写一封请假邮件，理由是家里有急事，需要请两天假。",
        "解释一下什么是机器学习中的过拟合，以及如何避免。",
        "推荐五本适合初学者阅读的中国古典文学作品，并简要说明理由。",
        "如何在家里做一道正宗的麻婆豆腐？请列出材料和步骤。",
        "用通俗的语言解释一下区块链是什么。",
    ],
}


def post(port: int, payload: dict) -> dict:
    request = urllib.request.Request(
        f"http://127.0.0.1:{port}/generate",
        data=json.dumps(payload).encode(),
        headers={"content-type": "application/json"},
    )
    with urllib.request.urlopen(request, timeout=3600) as response:
        return json.loads(response.read())


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, default=30401)
    parser.add_argument("--model", default="/data/Qwen4-35B-A3B-abliterated-fp8")
    parser.add_argument("--max-tokens", type=int, default=256)
    parser.add_argument("--modes", default="greedy,model")
    parser.add_argument("--concurrency", type=int, default=1)
    parser.add_argument("--per-kind", type=int, default=6, help="prompts of each type")
    args = parser.parse_args()

    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    for mode in args.modes.split(","):
        sampling = {"max_new_tokens": args.max_tokens}
        if mode == "greedy":
            sampling["temperature"] = 0
        totals = {}

        def run(item):
            kind, prompt = item
            text = tokenizer.apply_chat_template(
                [{"role": "user", "content": prompt}], tokenize=False, add_generation_prompt=True
            )
            start = time.time()
            meta = post(args.port, {"text": text, "sampling_params": sampling})["meta_info"]
            return kind, meta, time.time() - start

        items = [(kind, prompt) for kind, prompts in PROMPTS.items() for prompt in prompts[: args.per_kind]]
        with concurrent.futures.ThreadPoolExecutor(args.concurrency) as pool:
            for kind, meta, seconds in pool.map(run, items):
                entry = totals.setdefault(kind, [0, 0, 0, 0, 0.0, []])
                histogram = meta.get("spec_correct_drafts_histogram") or []
                entry[5] += [0] * (len(histogram) - len(entry[5]))
                for index, count in enumerate(histogram):
                    entry[5][index] += count
                entry[0] += meta.get("spec_num_correct_drafts", 0)
                entry[1] += meta.get("spec_num_proposed_drafts", 0)
                entry[2] += meta.get("spec_verify_ct", 0)
                entry[3] += meta["completion_tokens"]
                entry[4] += seconds
        for kind, (correct, proposed, verifies, tokens, seconds, histogram) in totals.items():
            # P(at least j drafts accepted) from the histogram: what a chain of j drafts would yield.
            reach = [sum(histogram[j:]) / max(sum(histogram), 1) for j in range(1, len(histogram))]
            print(
                f"{mode:6s} {kind:8s} P(>=j accepted) j=1..{len(reach)}: "
                + " ".join(f"{r:.3f}" for r in reach)
                + "  tokens/verify at k=1..: "
                + " ".join(f"{1 + sum(reach[:k]):.2f}" for k in range(1, len(reach) + 1))
            )
            print(
                f"{mode:6s} {kind:8s} accept/draft {correct / max(proposed, 1):.3f}  "
                f"accepted/verify {correct / max(verifies, 1):.2f}  tokens/verify {tokens / max(verifies, 1):.2f}  "
                f"({tokens} tokens, {verifies} verifies, {tokens / seconds:.1f} tok/s a request)"
            )


if __name__ == "__main__":
    main()
