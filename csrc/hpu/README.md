# Gaudi native sources for DeepSeek-V4.1

The device kernels and host glue the DeepSeek-V4.1 Gaudi path loads at run time, kept in-tree so they can be changed
and rebuilt here. Until a build from this tree is wired into the launch, the server still loads the prebuilt
libraries from `SGLANG_HPU_DSV4_NATIVE_LIBRARY_DIR` and `SGLANG_HPU_TP2_BRIDGE`.

| Directory | What it builds | Loaded as |
| --- | --- | --- |
| `deepseek_v4/` | the TPC kernels (`kernels/*.c`, 181) embedded in one host library (`host/*.cpp`) | `libdeepseek_v4_gaudi2_kernels.so` |
| `deepseek_v4/pytorch/` | the PyTorch custom-op extension over that library | `hpu_dsv4_sparse_attn_pt2*.so` |
| `deepseek_v41/` | the host-side gather extension | `dsv41_host_gather*.so` |
| `flashinfer_gaudi/` | shared norm math the attention / FFN norm kernels include, and the flashinfer-style ops | - |
| `tp2_bridge/` | the TP2 native-graph bridge (`tp2_fused_ar_norm_bridge.cpp`, `build_tp2_fused_ar_norm_bridge.py`) | `tp2_fused_ar_norm_bridge.so` |

`deepseek_v41_build.json` is the build record of the prebuilt kernel library: the SHA-256 of every source it was
built from. The TP2 bridge ABI sidecar is generated when that bridge is built and is not checked in here.

## Building the kernel library

```bash
cmake -S csrc/hpu/deepseek_v4 -B /data/dsv41-1017/build-kernels -DCMAKE_BUILD_TYPE=Release
make -C /data/dsv41-1017/build-kernels -j64
(cd /data/dsv41-1017/build-kernels && ctest)
```

Needs `tpc-clang` (TPC compiler 2.7.33 was used) and the Habana headers in `/usr/include/habanalabs` and
`/usr/lib/habanatools/include`. A rebuild from this tree reproduces the prebuilt library's device code: every
kernel's `.text` and `.KernelInfo` are byte-identical; only four bytes of `.tpc_metadata` differ (a stamp that
follows the source path).

## Building the TP2 bridge

`tp2_bridge/build_tp2_fused_ar_norm_bridge.py --bridge-source 3rdparty/gaudi-pytorch-bridge ...` compiles against the Gaudi
PyTorch bridge sources (not included here; see `3rdparty/README.md`) and a configured build directory of them.
The prebuilt bridge recorded two bridge headers
(`habana_eager/graph_storage.h`, `graph_execs_group.h`) whose hashes differ from the bridge checkouts on the build
host today, so a rebuild of the bridge is not yet known to be faithful.

## Licenses

Apache-2.0 (`LICENSE`); the TPC kernels and host glue also carry the Habana Labs notice in `deepseek_v4/NOTICE`.
