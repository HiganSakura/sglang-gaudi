# Intel Gaudi2 / HPU fork of SGLang

This repository is a snapshot of Intel Gaudi2 (HPU) work on top of upstream
SGLang. It is based on upstream commit `588049fe2e` (2026-09-27) and adds the
HPU backend, native Gaudi2 kernels, ahead-of-time (AOT) execution paths, and
model ports accumulated through 2026-12-09.

> **Status:** experimental research code. Development and validation were done
> on 8x Intel Gaudi2 with SynapseAI 1.24.1-482, Python 3.12, and the Habana
> PyTorch bridge. The development hardware has been retired, so this snapshot
> has not been re-validated since 2026-12-09. Treat all performance figures in
> the notes as historical measurements. Reproducing them requires matching
> Gaudi2 hardware, driver, and SDK versions.

Historical benchmark results and their measurement conditions are collected in
[`BENCHMARKS.md`](BENCHMARKS.md).

## What is included

| Area | Where |
| --- | --- |
| HPU platform, arguments and runtime wiring | `python/sglang/srt/platforms/hpu.py`, `python/sglang/srt/hardware_backend/hpu/` |
| HPU attention, MoE, GDN, QSA and Qwen4 paths | `python/sglang/srt/hardware_backend/hpu/`, `python/sglang/srt/models/qwen4_exp.py` |
| Gaudi2 TPC kernels and host glue | `csrc/hpu/` (including `deepseek_v4/`, `flashinfer_gaudi/`, `minimax_h3/`, `tp2_bridge/`) |
| JIT HPU kernels | `python/sglang/kernels/ops/hpu/` |
| Rust AOT runtime and KV tier | `rust/sglang-hpu-moe/`, `rust/sglang-hpu-kv-tier/` |
| MiniMax-H3 diffusion on Gaudi | `python/sglang/multimodal_gen/` (`hpu.py`, `hpu_fp8.py`, `hpu_fused_sdpa.py`, `minimax_h3_aot.py`) |
| Documentation and working notes | `docs/docs/hardware-platforms/gaudi-hpus.mdx`, `docs/docs/hardware-platforms/gaudi-dsv4/`, `devtools/hpu/` |
| Unit tests | `test/registered/unit/test_hpu_*.py`, `test/registered/unit/test_gaudi_v41_*.py` |

The main model targets are DeepSeek-V4.1 on Gaudi2 (`dsv4` paths), Qwen3.8
and Qwen4 decode/prefill AOT recipes, and MiniMax-H3 diffusion on Gaudi2.
`devtools/hpu/README.md`, `devtools/hpu/DSV41.md`, and the Gaudi page in the
docs tree describe the build, launch, profiling, and benchmark workflows.

## Third-party and vendor components

This public snapshot deliberately does **not** redistribute proprietary or
vendor SDK trees, large binary drops, or private submodules that were present
in the private development repository. See [`3rdparty/README.md`](3rdparty/README.md)
for the list and upstream sources. In particular, the Intel/Habana SynapseAI
runtime package is not part of this repository; you must obtain a compatible
SDK installation from Intel/Habana yourself.

Some paths and launch profiles are configuration templates for a Gaudi2 host
(they use placeholder hostnames, addresses, and data paths). Nothing in the
checked-in `devtools/hpu/profiles/` is portable without setting those values
for your own environment.

## History and licensing

The public history contains upstream SGLang history through `588049fe2e`
followed by one snapshot commit containing this fork's work, so that internal
development history and removed vendor blobs do not leak into the public
repository.

SGLang is licensed under Apache-2.0. See `LICENSE`, `csrc/hpu/LICENSE`, and
`csrc/hpu/deepseek_v4/NOTICE` for the relevant notices. Several HPU files are
derived from or follow the design of the public `1Cat-vLLM-Gaudi` project and
Intel/Habana software; their original license and attribution notices are
retained.
