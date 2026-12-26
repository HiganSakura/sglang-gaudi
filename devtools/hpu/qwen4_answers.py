"""Final-answer correctness on a running server: `qwen4_answers.py run PORT OUT.json`, `qwen4_answers.py diff A.json B.json ...`.

Greedy, thinking off, full answers graded against the known value ("ANSWER: <n>" on the last line, else the last
number). Tasks:
  lookup / sum  - a shuffled table of N "itemK is stored in box B" facts (random boxes), one item's box, or the sum of
                  two items' boxes, at N = 100, 500, 1100, 1800 (~1.6K, ~8K, ~17K, ~28K tokens) and several depths
  gsm8k         - 60 GSM8K test questions, zero-shot
  gsm8k_long    - 24 more GSM8K questions after ~24K tokens of unrelated facts
"""
import concurrent.futures as cf, json, os, random, re, sys, time, urllib.request

GSM = os.environ.get("GSM8K_TEST", "/data/qwen4/gsm8k/test.jsonl")
FMT = "\nWork it out briefly, then give the final number on the last line as: ANSWER: <number>"


def table(n, seed):
    rng = random.Random(seed)
    boxes = {i: rng.randint(1, 999) for i in range(n)}
    order = list(range(n))
    rng.shuffle(order)
    return boxes, order


def facts_text(boxes, order):
    return "\n".join(f"Fact: item{i} is stored in box {boxes[i]}." for i in order)


def tasks():
    out = []
    for n in (100, 500, 1100, 1800):
        boxes, order = table(n, n)
        text = facts_text(boxes, order)
        for j, depth in enumerate((0.03, 0.3, 0.6, 0.97)):
            a = order[int(depth * (n - 1))]
            out.append((f"lookup{n}_{j}", "lookup", text + f"\n\nQuestion: which box holds item{a}?" + FMT, boxes[a]))
        rng = random.Random(n + 7)
        for j in range(4):
            a, b = rng.sample(range(n), 2)
            out.append((f"sum{n}_{j}", "sum", text + f"\n\nQuestion: what is the box number of item{a} plus the box number of item{b}?" + FMT, boxes[a] + boxes[b]))
    gsm = [json.loads(l) for l in open(GSM)]
    def gold(r):
        return int(r["answer"].split("####")[-1].strip().replace(",", ""))
    for k, r in enumerate(gsm[:60]):
        out.append((f"gsm{k}", "gsm8k", r["question"] + FMT, gold(r)))
    boxes, order = table(1500, 99)
    filler = "Reference notes (unrelated to the question below):\n" + facts_text(boxes, order)
    if os.environ.get("ANS_ONLY_LONG"):
        out = []
    for k, r in enumerate(gsm[60:60 + int(os.environ.get("ANS_LONG", "24"))]):
        out.append((f"gsmlong{k}", "gsm8k_long", filler + "\n\nNow solve this problem.\n" + r["question"] + FMT, gold(r)))
    return out


def parse(text):
    m = re.findall(r"ANSWER:\s*\**\s*\$?(-?[\d,]*\.?\d+)", text)
    if not m:
        m = re.findall(r"-?\d[\d,]*\.?\d*", text)
    if not m:
        return None
    try:
        v = float(m[-1].replace(",", ""))
        return int(v) if v == int(v) else v
    except ValueError:
        return None


def ask(port, prompt):
    body = {"model": "default", "temperature": 0, "max_tokens": 600,
            "messages": [{"role": "user", "content": prompt}], "chat_template_kwargs": {"enable_thinking": False}}
    req = urllib.request.Request(f"http://127.0.0.1:{port}/v1/chat/completions", json.dumps(body).encode(),
                                 {"Content-Type": "application/json"})
    d = json.load(urllib.request.urlopen(req, timeout=3600))
    return d["choices"][0]["message"]["content"], d["usage"]["prompt_tokens"]


def run(port, out):
    ts = tasks()
    results = {}
    t0 = time.time()
    with cf.ThreadPoolExecutor(4) as pool:
        futs = {pool.submit(ask, port, p): (name, kind, gold) for name, kind, p, gold in ts}
        for f in cf.as_completed(futs):
            name, kind, gold = futs[f]
            text, ptok = f.result()
            got = parse(text)
            results[name] = {"kind": kind, "gold": gold, "got": got, "ok": got == gold, "prompt_tokens": ptok, "text": text}
    json.dump(results, open(out, "w"), indent=1)
    summary(results, out)
    print(f"{time.time() - t0:.0f} s")


def summary(r, label):
    kinds = {}
    for v in r.values():
        k = kinds.setdefault(v["kind"], [0, 0])
        k[0] += v["ok"]
        k[1] += 1
    toks = {}
    for v in r.values():
        toks.setdefault(v["kind"], []).append(v["prompt_tokens"])
    print(label + ": " + ", ".join(f"{k} {a}/{b}" for k, (a, b) in kinds.items()) +
          f"; total {sum(a for a, _ in kinds.values())}/{len(r)}")


def diff(paths):
    rs = [json.load(open(p)) for p in paths]
    for p, r in zip(paths, rs):
        summary(r, p)
    names = sorted(rs[0])
    for n in names:
        oks = [r[n]["ok"] for r in rs]
        if len(set(oks)) > 1:
            print(f"  {n} ({rs[0][n]['prompt_tokens']} tok, gold {rs[0][n]['gold']}): " +
                  "  ".join(f"{'OK' if r[n]['ok'] else 'WRONG'}={r[n]['got']}" for r in rs))
    same = sum(len({r[n]["text"] for r in rs}) == 1 for n in names)
    print(f"identical full answers across all: {same}/{len(names)}")


if __name__ == "__main__":
    if sys.argv[1] == "run":
        run(int(sys.argv[2]), sys.argv[3])
    else:
        diff(sys.argv[2:])
