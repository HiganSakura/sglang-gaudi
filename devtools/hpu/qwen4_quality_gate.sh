#!/bin/bash
# The Qwen4 quality gate a decode change passes before production (devtools/hpu/README.md, "FP8 experts + FP8 KV"),
# against a server booted from the full production profile on a free module, e.g.
#   devtools/hpu/qwen38_serve.sh --boot --profile qwen4-35b-a3b-abliterated-fp8-card     # module 0, port 30401
#   nohup devtools/hpu/qwen4_quality_gate.sh 30401 /data/qwen4/gate-$(git rev-parse --short HEAD) &
# Steps, short ones first: greedy decode scored by the server's own prefill (reference_check card + reference),
# vision, serve features with and without tool rounds, GSM8K 5-shot 400, needles at 64K / 250K / 1M (the 1M prefill
# takes ~45 min). Each step's output goes to OUT/<step>.txt; OUT/summary.txt gets one line a step. Never point it at
# production's port.
set -u
PORT=$1
OUT=$2
MODEL=${QWEN4_GATE_MODEL:-Qwen4-35B-A3B-abliterated}
HERE=$(cd "$(dirname "$0")" && pwd)
PYTHON=${QWEN38_PYTHON:-/opt/habana-venv/bin/python}
mkdir -p "$OUT"
step() {
  local name=$1
  shift
  local started=$SECONDS
  "$@" > "$OUT/$name.txt" 2>&1
  echo "$name: exit $? after $((SECONDS - started)) s; $(tail -n 2 "$OUT/$name.txt" | tr '\n' ' ' | cut -c1-200)" \
    >> "$OUT/summary.txt"
}
step reference_card "$PYTHON" "$HERE/reference_check.py" card "$PORT" "$OUT/reference.json"
step reference_score "$PYTHON" "$HERE/reference_check.py" reference "$PORT" "$OUT/reference.json"
step vision "$PYTHON" "$HERE/qwen38_vision_check.py" "$PORT" "$MODEL"
step features "$PYTHON" "$HERE/serve_features_check.py" "$PORT" "$MODEL"
step features_tools "$PYTHON" "$HERE/serve_features_check.py" "$PORT" "$MODEL" --tool-rounds
step gsm8k "$PYTHON" -m sglang.test.few_shot_gsm8k --port "$PORT" --num-shots 5 --num-questions 400 \
  --data-path /data/qwen4/gsm8k/test.jsonl
step needles "$PYTHON" "$HERE/long_context_check.py" --port "$PORT" --tokens 64000 250000 1000000
echo "done" >> "$OUT/summary.txt"
