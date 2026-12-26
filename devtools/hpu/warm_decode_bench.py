"""Warm-pool decode bench: repeat one short greedy request and report per-token decode time with the pool's fetch delta.

usage: python3 devtools/hpu/warm_decode_bench.py PORT PROMPT MAX_NEW REPEATS [STATUS_JSON]
A run whose fetch delta is 0 measured the step with no page-in at all (the eager-dispatch floor).
"""
import json
import sys
import time
import urllib.request

port, prompt, max_new, repeats = int(sys.argv[1]), sys.argv[2], int(sys.argv[3]), int(sys.argv[4])
status_path = sys.argv[5] if len(sys.argv) > 5 else "/tmp/dsv41-status/card0.json"


def pool():
    try:
        with open(status_path) as handle:
            experts = json.load(handle).get("experts", {})
        return {k: experts.get(k) for k in ("fetches", "hits", "evictions", "lane", "mass_dropped_fraction", "true_rate_window")}
    except (OSError, ValueError):
        return {}


def run():
    body = json.dumps({
        "text": prompt,
        "sampling_params": {"temperature": 0, "max_new_tokens": max_new, "ignore_eos": True},
        "stream": True,
    }).encode()
    request = urllib.request.Request(f"http://127.0.0.1:{port}/generate", data=body,
                                     headers={"Content-Type": "application/json"})
    start = time.perf_counter()
    stamps, text = [], ""
    with urllib.request.urlopen(request, timeout=3600) as response:
        for raw in response:
            line = raw.decode().strip()
            if not line.startswith("data:") or line == "data: [DONE]":
                continue
            stamps.append(time.perf_counter() - start)
            text = json.loads(line[5:]).get("text", text)
    return stamps, text


for index in range(repeats):
    before = pool()
    stamps, text = run()
    time.sleep(1.5)  # the status file publishes on the step cadence; let the last step land
    after = pool()
    ttft = stamps[0] if stamps else float("nan")
    gaps = [b - a for a, b in zip(stamps, stamps[1:])]
    decode = sum(gaps) / len(gaps) if gaps else float("nan")
    delta = {k: (after.get(k) or 0) - (before.get(k) or 0) for k in ("fetches", "hits", "evictions", "lane")}
    print(json.dumps({
        "run": index, "ttft_s": round(ttft, 3), "decode_s_per_token": round(decode, 4),
        "gaps": [round(g, 3) for g in gaps], "fetch_delta": delta["fetches"], "hit_delta": delta["hits"],
        "evict_delta": delta["evictions"], "lane_delta": delta["lane"], "mass_dropped": after.get("mass_dropped_fraction"), "text": text[-80:],
    }), flush=True)
