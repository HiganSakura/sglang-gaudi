# SGLang Gaudi2 / HPU

An experimental Intel Gaudi2 (HPU) fork of [SGLang](https://github.com/sgl-project/sglang).
It is based on upstream commit `588049fe2e` (2026-09-27) and adds the Gaudi2
platform backend, native TPC kernels, ahead-of-time execution paths, and model
ports accumulated through 2026-12-09.

> **Status: experimental research snapshot, hardware retired.**
> Development and validation were done on 8x Intel Gaudi2 with SynapseAI
> 1.24.1-482, Python 3.12, and the Habana PyTorch bridge. The development
> machines have been sold, so this code has **not** been re-validated since
> 2026-12-09. Performance numbers in the working notes are historical
> measurements, not current guarantees.

See [`GAUDI_HPU.md`](GAUDI_HPU.md) for the full scope, status, and licensing
notes.

## What this fork adds

- **HPU platform and runtime** — Gaudi2 device support, HCCL distributed
  initialization, platform/argument wiring, and attention backend dispatch in
  `python/sglang/srt/platforms/hpu.py` and
  `python/sglang/srt/hardware_backend/hpu/`.
- **Gaudi2 native kernels** — TPC kernels and host glue for DeepSeek-V4.1
  (MLA/compressor/indexer, MoE, mHC, GDN, engram), shared FlashInfer-style
  ops, MiniMax-H3 kernels, and the TP2 native bridge under `csrc/hpu/`.
- **AOT execution stack** — a Rust AOT runtime with prefill/decode recipes in
  `rust/sglang-hpu-moe/`, and a host-RAM/disk KV tier in
  `rust/sglang-hpu-kv-tier/`.
- **Model ports** — DeepSeek-V4.1-Flash on Gaudi2, Qwen3.8-27B and
  Qwen4-35B-A3B (including QSA, GDN, MoE router and MTP paths), and
  MiniMax-H3 diffusion on Gaudi2.
- **Development tooling and tests** — probes, benchmark/profile launchers and
  host profiles in `devtools/hpu/`, plus HPU unit tests under
  `test/registered/unit/`.

## Repository layout

| Path | Contents |
| --- | --- |
| `python/sglang/srt/platforms/hpu.py` | HPU platform registration and device properties |
| `python/sglang/srt/hardware_backend/hpu/` | HPU attention, MoE, GDN, QSA, DeepSeek-V4.1 (`dsv4/`) and native bridge integration |
| `python/sglang/kernels/ops/hpu/` | JIT HPU kernel definitions |
| `csrc/hpu/` | Gaudi2 native C/C++ kernels, PyTorch extensions and build files |
| `rust/sglang-hpu-moe/` | Card-free AOT compiler/runtime for Qwen3.8, Qwen4 and MiniMax-H3 |
| `rust/sglang-hpu-kv-tier/` | Tiered KV-cache host/disk helper |
| `devtools/hpu/` | Build scripts, profiles, probes, benchmarks and working notes |
| `docs/docs/hardware-platforms/gaudi-hpus.mdx` | Documentation for the HPU backend |
| `docs/docs/hardware-platforms/gaudi-dsv4/` | DeepSeek-V4.1 AOT investigation notes |
| `3rdparty/` | Upstream SGLang AMD files; vendor SDK notes in `3rdparty/README.md` |

## Getting started

### Prerequisites

- Intel Gaudi2 accelerators (the documented results were measured on 8 cards;
  many profiles target 1, 2 or 4 cards).
- A compatible Habana driver and SynapseAI runtime. The verified stack was
  SynapseAI `1.24.1-482` with Python 3.12 and the Habana PyTorch bridge.
- For rebuilding native kernels: `tpc-clang` and the Habana headers
  (`/usr/include/habanalabs`, `/usr/lib/habanatools/include`).
- Optional external components used during development (Triton Gaudi backend,
  Gaudi PyTorch bridge sources, etc.) are listed in
  [`3rdparty/README.md`](3rdparty/README.md). Proprietary SynapseAI packages
  are **not** redistributed in this repository.

### Read next

- [`GAUDI_HPU.md`](GAUDI_HPU.md) — project scope, status and licensing.
- [`docs/docs/hardware-platforms/gaudi-hpus.mdx`](docs/docs/hardware-platforms/gaudi-hpus.mdx) —
  HPU backend contract, DeepSeek-V4.1 launch arguments and environment switches.
- [`csrc/hpu/README.md`](csrc/hpu/README.md) — building the native kernel
  library and TP2 bridge.
- [`devtools/hpu/README.md`](devtools/hpu/README.md) and
  [`devtools/hpu/DSV41.md`](devtools/hpu/DSV41.md) — build/run profiles,
  profiling probes, benchmarks and measured results.
- [`devtools/hpu/profiles/`](devtools/hpu/profiles/) — launch profiles
  (templates; adjust model paths, host addresses and device assignment for
  your environment).

### Building the native kernel library

```bash
cmake -S csrc/hpu/deepseek_v4 -B build/hpu-kernels -DCMAKE_BUILD_TYPE=Release
cmake --build build/hpu-kernels -j
ctest --test-dir build/hpu-kernels
```

Then provide the built extension to SGLang through
`SGLANG_HPU_DSV4_NATIVE_LIBRARY_DIR`; see `csrc/hpu/README.md` and the Gaudi
documentation page for the full environment setup.

### Tests

```bash
PYTHONPATH=python python -m pytest test/registered/unit/test_hpu_*.py
```

Device-dependent tests require a working Gaudi2 + SynapseAI installation;
CPU-only tests and unit tests can be inspected without accelerators.

## Third-party components

The public snapshot keeps only upstream SGLang's `3rdparty/amd` plus a short
inventory in [`3rdparty/README.md`](3rdparty/README.md). Large vendor source
trees, proprietary SDK binaries, and private submodules from the original
development tree are intentionally omitted. See
[`3rdparty/README.md`](3rdparty/README.md) for upstream sources and notes.

## License and attribution

This fork retains SGLang's Apache-2.0 [`LICENSE`](LICENSE). Native HPU sources
also include `csrc/hpu/LICENSE` and `csrc/hpu/deepseek_v4/NOTICE`; portions of
the HPU implementation follow or derive from the public `1Cat-vLLM-Gaudi`
project and Intel/Habana software, and retain their attribution notices.

The public history consists of upstream SGLang history through
`588049fe2e` plus one snapshot commit, keeping removed vendor blobs and internal
development history out of the public repository.

## Upstream SGLang

For general SGLang installation, OpenAI-compatible serving, supported hardware
and community resources, see the upstream project:

- Repository: <https://github.com/sgl-project/sglang>
- Documentation: <https://docs.sglang.io/>
- [Upstream getting started](https://docs.sglang.io/get_started/install.html) ·
  [Cookbook](https://docs.sglang.io/cookbook) ·
  [Contribution guide](https://docs.sglang.io/developer_guide/contribution_guide.html)
