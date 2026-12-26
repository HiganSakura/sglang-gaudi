# Third-party components

This public snapshot only keeps the upstream SGLang `3rdparty/amd` files.
The following components were used in private development and are not
redistributed here:

| Component | Upstream / source | Notes |
| --- | --- | --- |
| SynapseAI runtime package (`synapse-1.24.1/` in the private tree) | Intel/Habana SynapseAI 1.24.1-482 package | Proprietary SDK binaries, headers, and docs; obtain from Intel/Habana under its license. |
| `Intel_Gaudi3_Software/` | `heyuanliu-intel/Intel_Gaudi3_Software` | Older public source snapshot with local backports; huge vendored tree, not included. |
| `hcl/` | `HabanaAI/HCL` | Local changes documented in the private tree; not included. |
| `gaudi-pytorch-bridge/` | `HabanaAI/gaudi-pytorch-bridge` (Apache-2.0) | Local changes documented in the private tree; not included. |
| `gaudi-pytorch-bridge-deps/` | CMake FetchContent dependencies of the bridge | Not included. |
| `triton-gaudi/` | Gaudi2 Triton backend fork | Not included; `python/sglang/kernels/ops/hpu/` expects a compatible installation. |
| `habana_frameworks/` | Habana frameworks Python package | Not included (was a private Git submodule). |

Some build scripts under `devtools/hpu/` and `csrc/hpu/` expect these trees to
be placed under `3rdparty/` (or pointed to by an environment variable) if you
want to reproduce the original native builds. They are optional for reading
and using the Python-side code, but native Gaudi2 execution requires a matching
SynapseAI installation.
