#!/bin/bash
export PT_HPU_LAZY_ACC_PAR_MODE="0"
export ENABLE_CONSOLE=true
export LOG_LEVEL_ALL=4
export SGLANG_WARMUP_TIMEOUT="7200"
export PT_HPU_EAGER_PIPELINE_ENABLE="1"
export PT_HPU_RECIPE_CACHE_CONFIG="/data/dsv41-1017/recipe-cache-decode/rank{rank},false,8192,false"
export PT_HPU_LAZY_MODE="0"
export SGLANG_HPU_DSV41_RUNTIME_INDEXER="1"
export PT_HPU_POOL_MEM_ACQUIRE_PERC="98"
export TP="2"
export SGLANG_HPU_DSV41_EXPERIMENTAL_TOPOLOGY="1"
export SGLANG_HPU_DSV41_PP_RESERVE_GB="0"
export SGLANG_HPU_DSV4_MOE_TRACE="1"
export HOME="/tmp/home"
export SGLANG_HPU_DSV4_MHC_GATES_FUSED="1"
export SGLANG_HPU_MOE_EXPERT_WINDOW="2"
export SGLANG_HPU_DSV4_ALL_NATIVE="1"
export SGLANG_HPU_DSV4_NATIVE_LIBRARY_DIR="/data/dsv41-1017/native/lib"
export SGLANG_HPU_DSV41_PREPARED_DIR="/data/dsv41-1017/prepared/"
export GC_KERNEL_PATH="/usr/lib/habanalabs/libtpc_kernels.so"
export PT_HPU_EAGER_COLLECTIVE_PIPELINE_ENABLE="1"
export SGLANG_HPU_DSV4_STEP_HPU_GRAPH="0"
export SGLANG_HPU_DSV41_DECODED_KV_STATE="1"
export PT_HPU_ENABLE_LAZY_COLLECTIVES="0"
export LD_LIBRARY_PATH="/tmp/habana-shadow:/opt/habana-venv/lib/python3.12/site-packages/habana_frameworks/torch/lib:"
export SGLANG_HPU_DSV4_PREPARED_MOE="1"
export SGLANG_HPU_DSV4_MOE_K128="1"
export MEM_FRACTION="0.94"
export SGLANG_HPU_DSV41_EXPERT_TP_SPLIT="1"
export LD_PRELOAD=$HOME/Dev/sglang-gaudi/3rdparty/synapse-1.24.1/usr/lib/habanalabs/libSynapse.so:$HOME/Dev/sglang-gaudi/3rdparty/synapse-1.24.1/usr/lib/habanalabs/libhcl.so HCCL_PRIM_COLLECTIVE_MASK=0 HCL_TP2_DIRECT_NIC_RS_AR=0 HCL_TP2_DIRECT_NIC_EXCHANGE=0 HCL_TP2_DIRECT_INPLACE_STAGING=0 HCL_TP2_DEDICATED_DIRECT_API=1 HCL_TP2_DIRECT_MAX_COUNT=163840 HCL_TP2_PRUNE_SCALEOUT_STREAMS=1 RUNTIME_SCALE_PATCHING=0 SGLANG_HPU_DSV41_PP_TIMING=2
export SGLANG_HPU_CAT_AS_SLICE_WRITES=1 SGLANG_HPU_DSV41_PP_TIMING=2
export SGLANG_HPU_TP2_BRIDGE=/data/tp2-bridge-build/tp2_fused_ar_norm_bridge.so
export VLLM_HPU_TP2_FUSED_AR_NORM_DIRECT_ALGORITHM=tp2-exchange
export SGLANG_HPU_TP2_PREPARED_GROUPS=1 VLLM_HPU_TP2_PREPARED_COMM=1
export SGLANG_HPU_TP2_NATIVE_GRAPH=1 VLLM_HPU_DSV41_GRAPH_REPLAY=1 VLLM_HPU_TP2_NATIVE_JOINT_PLAN=1
export SGLANG_HPU_TP2_FAST_REPLAY=1
export SGLANG_HPU_DSV41_N256_AT_LOAD=1
export SGLANG_HPU_DSV41_EMBED_IN_STEP=1
export SGLANG_HPU_DSV41_HEAD_IN_STEP=1
export SGLANG_HPU_HOST_DECODE_SLOTS=1
export SGLANG_HPU_DSV41_NATIVE_ROUTER=1
export SGLANG_HPU_DSV4_WORKER_CPUS=88,96,104,112 SGLANG_HPU_DSV4_WORKER_HELPER_CPUS="89-95;97-103;105-111;113-119"
export SGLANG_HPU_DSV41_ATTN_FP8=1
export SGLANG_HPU_DSV41_ENGRAM_REDUCE_IN_STEP=1
export SGLANG_HPU_KEEP_WARM_US=1000
export SGLANG_HPU_PP_DECODE_PULL=1
export SGLANG_HPU_DSV41_DEVICE_ENGRAM=1
export SGLANG_HPU_DSV41_PREFILL_MLA_BMM=1
export SGLANG_HPU_DSV41_PREFILL_SHARED_REINDEX=1
export SGLANG_HPU_DSV41_PREFILL_GROUPED_ROWS=192
export SGLANG_HPU_DSV41_TP_MHC_OVERLAP=1
export SGLANG_HPU_DSV41_PREFILL_FULL_SEARCH=1
export SGLANG_HPU_DSV41_PREFILL_INDEX_NATIVE=1
export SGLANG_HPU_DSV4_PREFILL_PAD=16,32,64,128,256,512,1024,2048,4096,8192
export SGLANG_HPU_DSV4_NATIVE_SINKHORN=1
export SGLANG_HPU_PP_SINGLE_BATCH=1
export SGLANG_HPU_DSV41_DECODE_SEARCH_FLOOR=2048
export SGLANG_HPU_DSV41_ENGRAM_SERVICE=/data/dsv41-1017/engram-service.json
export SGLANG_HPU_DSV41_SAMPLE_IN_STEP=1
export SGLANG_HPU_DSV41_SWA_STORE_AFTER_STEP=1
export SGLANG_HPU_PD_DECODE_PP_LOOP=1
export SGLANG_HPU_DSV41_NATIVE_ROUTER_ROWS=4
export SGLANG_HPU_DSV41_NATIVE_RMS_NORM=1
export SGLANG_HPU_DSV41_MLA_ROWS=1 SGLANG_HPU_DSV4_NATIVE_LIBRARY_DIR=/data/dsv41-1017/native-lib
exec /opt/habana-venv/bin/python -m sglang.launch_server --watchdog-timeout 3600 --model-path /data/DeepSeek-v4.1-Flash-1017 --served-model-name DeepSeek-V4.1-Flash-1017 --port 30012 --base-gpu-id 4 --nccl-port 31012 --disaggregation-mode decode --disaggregation-transfer-backend hpu_state --disaggregation-bootstrap-port 8998 --tp 2 --ep-size 1 --moe-a2a-backend none --context-length 1048576 --max-prefill-tokens 2048 --chunked-prefill-size 8192 --swa-full-tokens-ratio 0.02 --disable-radix-cache --mem-fraction-static 0.94 --max-total-tokens 1048576 --max-running-requests 4 --pp-max-micro-batch-size 4 --warmups decode_rows --disable-cuda-graph --pp-size 2 --tool-call-parser deepseekv41 --reasoning-parser deepseek-v41
