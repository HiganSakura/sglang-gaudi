#!/bin/bash
# Fetch SeedVR2-3B (ByteDance-Seed, Apache-2.0) for the Gaudi upscale trial: the official code at a pinned commit,
# the 3B DiT + VAE weights, and the few pure-Python deps the Gaudi venv lacks (installed --no-deps into a target dir,
# so the shared venv is untouched).
#
#   devtools/hpu/seedvr2/setup.sh            # ROOT=/data/seedvr2, PROXY=http://127.0.0.1:7890
#
# Layout: $ROOT/src (git checkout), $ROOT/weights (*.pth, *_emb.pt), $ROOT/pydeps (PYTHONPATH), $ROOT/hf (HF_HOME).
set -euo pipefail
root=${ROOT:-/data/seedvr2}
python=${PYTHON:-$HOME/Dev/sglang-venv/bin/python}
commit=e4de8c2  # ByteDance-Seed/SeedVR main, 2025
proxy=${PROXY:-http://127.0.0.1:7890}
export https_proxy=$proxy http_proxy=$proxy no_proxy=localhost,127.0.0.1
export HF_HOME=$root/hf HF_HUB_DISABLE_XET=1
[ -d "$root" ] || sudo -n install -d -o "$(id -un)" -g "$(id -gn)" "$root"
[ -d "$root/src/.git" ] || git clone -q https://github.com/ByteDance-Seed/SeedVR.git "$root/src"
git -C "$root/src" checkout -q "$commit"
mkdir -p "$root/weights" "$root/pydeps"
"$python" -m pip install -q --no-deps --target "$root/pydeps" omegaconf==2.3.0 antlr4-python3-runtime==4.9.3 \
    rotary-embedding-torch==0.5.3 beartype pyyaml
for f in ema_vae.pth seedvr2_ema_3b.pth pos_emb.pt neg_emb.pt; do
    for attempt in 1 2 3 4 5; do
        "$python" -c "from huggingface_hub import hf_hub_download as d; print(d('ByteDance-Seed/SeedVR2-3B', '$f', local_dir='$root/weights'))" && break
        sleep 60
    done
done
ls -la "$root/weights"
