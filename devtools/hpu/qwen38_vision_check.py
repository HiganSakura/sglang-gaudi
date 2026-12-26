"""Does a running Qwen3.8 server see its images? python qwen38_vision_check.py PORT [MODEL]

Sends images whose answer is certain (a solid colour at several sizes, shapes, text, the same image twice for
the prefix cache, a text-only request in between) and exits non-zero on any wrong answer or error. Needs
PIL and a server started from a profile of devtools/hpu/profiles.

History: before 2026-11-24 every image was answered as if it were black (the AOT prefill ignored the image
features); this check catches that and the 2026-11-23 vision attention out-of-memory (a 2880x1800 image).
"""

import base64
import io
import json
import sys
import urllib.request

from PIL import Image, ImageDraw, ImageFont

PORT = sys.argv[1]
MODEL = sys.argv[2] if len(sys.argv) > 2 else "qwen3.8-27b-abliterated"
failures = []


def data_uri(im):
    buf = io.BytesIO()
    im.save(buf, "PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


def ask(images, question, max_tokens=40):
    content = [{"type": "image_url", "image_url": {"url": data_uri(im)}} for im in images]
    content.append({"type": "text", "text": question})
    body = json.dumps(
        {"model": MODEL, "messages": [{"role": "user", "content": content}], "max_tokens": max_tokens,
         "temperature": 0, "chat_template_kwargs": {"enable_thinking": False}}
    ).encode()
    req = urllib.request.Request(f"http://127.0.0.1:{PORT}/v1/chat/completions", data=body,
                                 headers={"Content-Type": "application/json"})
    reply = json.load(urllib.request.urlopen(req, timeout=300))
    return reply["choices"][0]["message"]["content"].strip()


def check(label, answer, expected):
    ok = expected.lower() in answer.lower()
    print(("ok    " if ok else "WRONG ") + f"{label}: {answer[:80]!r} (wanted {expected!r})", flush=True)
    if not ok:
        failures.append(label)


COLOURS = {"red": (220, 30, 30), "green": (30, 170, 60), "blue": (30, 60, 220)}
for size in ((224, 224), (640, 480), (2880, 1800)):
    for name, rgb in COLOURS.items():
        check(f"{size} {name}", ask([Image.new("RGB", size, rgb)], "What single colour fills this image? One word."), name)

shapes = Image.new("RGB", (640, 480), (255, 255, 255))
draw = ImageDraw.Draw(shapes)
draw.rectangle([60, 80, 280, 400], fill=COLOURS["blue"])
draw.ellipse([360, 100, 600, 340], fill=COLOURS["green"])
for _ in range(2):  # the second request is a prefix-cache hit
    check("blue square", ask([shapes], "What colour is the square? One word."), "blue")
check("green circle", ask([shapes], "What colour is the circle? One word."), "green")

text = Image.new("RGB", (1200, 400), (255, 255, 255))
try:
    font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 40)
except OSError:
    font = ImageFont.load_default(size=40)
draw = ImageDraw.Draw(text)
for y, line in ((60, "The quick brown fox jumps over"), (140, "the lazy dog. Invoice #48213"), (220, "Total: 1,375.90 USD")):
    draw.text((40, y), line, fill=(0, 0, 0), font=font)
answer = ask([text], "Transcribe all text in the image exactly.", max_tokens=80)
for expected in ("quick brown fox", "48213", "1,375.90"):
    check(f"text {expected}", answer, expected)

check("two images", ask([Image.new("RGB", (640, 480), COLOURS["red"]), Image.new("RGB", (640, 480), COLOURS["blue"])],
                        "Image 1 and image 2 are solid colours. Name the colour of image 2. One word."), "blue")

reply = urllib.request.urlopen(urllib.request.Request(
    f"http://127.0.0.1:{PORT}/v1/chat/completions",
    data=json.dumps({"model": MODEL, "messages": [{"role": "user", "content": "What is 17 + 25? Number only."}],
                     "max_tokens": 8, "temperature": 0, "chat_template_kwargs": {"enable_thinking": False}}).encode(),
    headers={"Content-Type": "application/json"}), timeout=120)
check("text only after images", json.load(reply)["choices"][0]["message"]["content"], "42")

if failures:
    sys.exit(f"{len(failures)} wrong: {failures}")
print("all ok")
