"""Time-to-first-token of long chat turns (opencode-like): `qwen4_chat_ttft.py PORT [chars]`. Turn 1 sends a long
conversation (cold), turn 2 the same plus one short user message (prefix cached); py-spy profiles of the server's
processes during turn 2 (sudo py-spy) go to $TTFT_SPY_DIR/ttft-*.raw (default the current directory)."""
import glob, json, os, subprocess, sys, time, urllib.request

port = int(sys.argv[1]); target = int(sys.argv[2]) if len(sys.argv) > 2 else 1_500_000
REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
src = "".join(open(f).read() for f in sorted(glob.glob(os.path.join(REPO, "python/sglang/srt/managers/*.py"))))
msgs = [{"role": "system", "content": "You are a coding agent."}]
i = 0
while sum(len(m["content"]) for m in msgs) < target:
    o = (i * 4000) % (len(src) - 4000)
    msgs.append({"role": "user" if i % 2 == 0 else "assistant", "content": src[o:o + 4000]}); i += 1
if msgs[-1]["role"] == "assistant":
    msgs.append({"role": "user", "content": "Summarize the code above in one line."})


def turn(messages):
    body = {"model": "default", "messages": messages, "max_tokens": 8, "temperature": 0, "stream": True,
            "stream_options": {"include_usage": True}, "chat_template_kwargs": {"enable_thinking": False}}
    data = json.dumps(body).encode()
    req = urllib.request.Request(f"http://127.0.0.1:{port}/v1/chat/completions", data, {"Content-Type": "application/json"})
    t = time.time(); first = None; usage = None
    with urllib.request.urlopen(req, timeout=3600) as r:
        for line in r:
            if not line.startswith(b"data: ") or line.strip() == b"data: [DONE]":
                continue
            d = json.loads(line[6:])
            if first is None and d.get("choices") and (d["choices"][0]["delta"].get("content") or d["choices"][0]["delta"].get("reasoning_content")):
                first = time.time() - t
            usage = d.get("usage") or usage
    return first, time.time() - t, usage, len(data)


f, total, u, size = turn(msgs)
print(f"turn 1 (cold): body {size / 1e6:.2f} MB, first token {f:.2f}s, total {total:.2f}s, usage {u}", flush=True)
msgs2 = msgs + [{"role": "assistant", "content": "ok"}, {"role": "user", "content": "Now list three risks."}]
main = subprocess.run(["pgrep", "-f", f"launch_server.*--port {port}"], capture_output=True, text=True).stdout.split()[0]
kids = subprocess.run(["pgrep", "-P", main], capture_output=True, text=True).stdout.split()
spies = [subprocess.Popen(["sudo", "-n", "/opt/habana-venv/bin/py-spy", "record", "-p", p, "-d", "20", "-r", "100", "-f", "raw",
                           "--nonblocking", "-o", os.path.join(os.environ.get("TTFT_SPY_DIR", "."), f"ttft-{n}.raw")], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
         for n, p in [("main", main)] + [(open(f"/proc/{k}/comm").read().strip().replace(":", "_"), k) for k in kids]]
time.sleep(1.5)
f, total, u, size = turn(msgs2)
print(f"turn 2 (cached): body {size / 1e6:.2f} MB, first token {f:.2f}s, total {total:.2f}s, usage {u}", flush=True)
for s in spies:
    s.wait()
