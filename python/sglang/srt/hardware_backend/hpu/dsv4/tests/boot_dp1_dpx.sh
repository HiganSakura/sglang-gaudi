#!/bin/bash
# The one-card DP-X boot that gets a server up (SERVING_PERFORMANCE.md 528).  It starts the HTTP server and dies at
# the first forward, in the engram path - not in the expert cache.  Every value here was measured, not guessed:
#   EXPERT_RESIDENT_GB=32    the 64 GB default leaves the KV solver no memory (it asks for mem-fraction 0.877)
#   max-total-tokens         the slotted attention keeps one request's geometry and refuses a bigger pool
#   PREPARED_MOE=1           the prepared operator takes the planes unchanged; without it a layer is repacked
#   NATIVE_LIBRARY_DIR       the native DSV4.1 extension, without which the preload raises
set -x
export PT_HPU_LAZY_MODE=0
export PT_HPU_LAZY_ACC_PAR_MODE=0
export PT_HPU_EAGER_PIPELINE_ENABLE=1
export PT_HPU_POOL_MEM_ACQUIRE_PERC=98
export PT_HPU_RECIPE_CACHE_CONFIG=/tmp/recipes-dp1,false,8192,false
export GC_KERNEL_PATH=/usr/lib/habanalabs/libtpc_kernels.so
export SGLANG_HPU_DSV41_PREPARED_DIR=/var/lib/vllm/models/prepared/
export SGLANG_HPU_DSV41_EXPERT_TP_SPLIT=1
export SGLANG_HPU_DSV4_PREPARED_MOE=1
export SGLANG_HPU_DSV41_TRACE_POSTPROCESS=1
export SGLANG_HPU_DSV4_NATIVE_LIBRARY_DIR=/data/dsv41-1017/native/lib
export SGLANG_HPU_DSV41_EXPERT_RESIDENT_GB=32
export LD_LIBRARY_PATH=/data/dsv41-1017/native/lib:$HOME/Dev/sglang-gaudi/3rdparty/synapse-1.24.1/usr/lib/habanalabs:$LD_LIBRARY_PATH
export SGLANG_WARMUP_TIMEOUT=300
export HOME=/tmp/home
unset LD_PRELOAD
exec /opt/habana-venv/bin/python -m sglang.launch_server \
  --model-path /var/lib/vllm/models/prepared \
  --tp-size 1 --pp-size 1 --dp-size 1 \
  --host 127.0.0.1 --port 30099 \
  --mem-fraction-static 0.92 --max-running-requests 6 --max-total-tokens 1048576 \
  --disable-cuda-graph || true
