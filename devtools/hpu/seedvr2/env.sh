# Source before any SeedVR2 run on a card: the vendored Synapse every Gaudi server here uses, and its stock TPC
# kernels (without GC_KERNEL_PATH every graph fails with synStatus 26). Eager mode, like the H3 server.
_seedvr2_repo=$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)
_seedvr2_syn=$_seedvr2_repo/3rdparty/synapse-1.24.1/usr/lib/habanalabs
export LD_LIBRARY_PATH="$_seedvr2_syn:${LD_LIBRARY_PATH:-}"
export GC_KERNEL_PATH="$_seedvr2_syn/libtpc_kernels.so"
export PT_HPU_LAZY_MODE=${PT_HPU_LAZY_MODE:-0}
# Conv outputs in the plain layout: converting a permuted 1440p VAE activation for its group norm took a 35 GB
# Synapse workspace, which the pool then keeps.
export PT_HPU_ENABLE_SYNAPSE_OUTPUT_PERMUTE=0
export PT_HPU_RECIPE_CACHE_CONFIG=${PT_HPU_RECIPE_CACHE_CONFIG:-/data/seedvr2/recipe-cache,false,16384,false}
# CUDA's autocast op lists (torch/csrc/autocast_mode.cpp). Habana's default BF16 list also lowers mul, mean, layer and
# group norm, which demoted SeedVR2's FP32 norm math: DiT output cos 0.960 vs 0.9996 for CPU BF16 autocast.
export PT_HPU_AUTOCAST_LOWER_PRECISION_OPS_LIST="$_seedvr2_repo/devtools/hpu/seedvr2/autocast_bf16_ops.txt"
export PT_HPU_AUTOCAST_FP32_OPS_LIST="$_seedvr2_repo/devtools/hpu/seedvr2/autocast_fp32_ops.txt"
unset LD_PRELOAD
