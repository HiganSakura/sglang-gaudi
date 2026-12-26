# SPDX-License-Identifier: Apache-2.0
"""Build against the source/generated headers of the installed Gaudi Bridge."""

import os
from pathlib import Path

from setuptools import setup
from torch.utils.cpp_extension import BuildExtension, CppExtension
from habana_frameworks.torch.utils.lib_utils import get_include_dir, get_lib_dir
import habana_frameworks.torch as htorch

# Match the Habana PyTorch backend variant that the runtime actually loads:
# the "fork" build exposes the plain names, the upstream build the .upstream ones.
_LIB_SUFFIX = "" if htorch.is_torch_fork else ".upstream"


# The bridge is vendored (3rdparty/gaudi-pytorch-bridge) and built by devtools/hpu/build_bridge.sh.
_VENDORED_BRIDGE = Path(__file__).resolve().parents[4] / "3rdparty" / "gaudi-pytorch-bridge"
_BRIDGE_BUILD = Path("/data/bridge-vendored-build")
_BRIDGE_DEPS = _VENDORED_BRIDGE.parent / "gaudi-pytorch-bridge-deps"


def directory(name, default):
    value = Path(os.environ.get(name) or default)
    if not value.is_dir():
        raise RuntimeError(f"{name} ({value}) must point to the matching Gaudi Bridge headers")
    return value.resolve()


bridge = directory("GAUDI_PYTORCH_BRIDGE_ROOT", _VENDORED_BRIDGE)
build = directory("GAUDI_PYTORCH_BRIDGE_BUILD_ROOT", _BRIDGE_BUILD)
includes = [
    get_include_dir(),
    "/usr/include/habanalabs",
    "/usr/include/habanalabs/hl_logger",
    # gc_interface.h for the TPC glue headers (host/*.hpp), from the installed TPC tools.
    "/usr/lib/habanatools/include",
    str(bridge),
    str(bridge / "pytorch_helpers"),
    str(bridge / "python_packages/habana_frameworks/torch/jit/csrc"),
    str(bridge / "pytorch_helpers/habana_helpers/habana_serialization/include"),
    str(build),
    str(build / "_deps"),
    # The bridge's dependencies are vendored beside it (devtools/hpu/build_bridge.sh configures from them), not
    # fetched into the build's _deps.
    str(_BRIDGE_DEPS / "abseil-cpp"),
    str(_BRIDGE_DEPS / "magic_enum/include"),
    str(_BRIDGE_DEPS / "fmt/include"),
    str(_BRIDGE_DEPS / "exprtk/include"),
    str(_BRIDGE_DEPS / "nlohmann_json/include"),
]
if os.environ.get("GAUDI_HL_LOGGER_INCLUDE"):
    includes.append(str(directory("GAUDI_HL_LOGGER_INCLUDE")))

setup(
    name="hpu_dsv4_sparse_attn_pt2",
    ext_modules=[
        CppExtension(
            "hpu_dsv4_sparse_attn_pt2",
            [
                "hpu_dsv4_sparse_attn_pt2.cpp", "hpu_dsv4_mhc_pt2.cpp", "hpu_dsv4_router_pt2.cpp",
                "hpu_dsv4_mxfp4_mme_pt2.cpp", "hpu_dsv4_native_attention_pt2.cpp", "hpu_dsv4_sinkhorn_pt2.cpp",
                "hpu_dsv41_mxfp4_mme_pt2.cpp", "hpu_dsv41_expert_n256_pt2.cpp", "hpu_dsv41_grouped_n256_pt2.cpp",
                "hpu_dsv41_route_pack_pt2.cpp", "hpu_dsv41_prefill_permuted_pt2.cpp",
                "hpu_dsv41_prefill_q_projection_pt2.cpp", "hpu_dsv41_prefill_index_pt2.cpp",
                "hpu_dsv41_prefill_topk_pt2.cpp", "hpu_dsv41_prefill_route_pt2.cpp", "hpu_dsv41_prefill_mhc_pt2.cpp",
                "hpu_dsv41_candidate_gather_pt2.cpp", "hpu_dsv41_prefill_flash_pt2.cpp",
                "hpu_dsv41_prefill_sparse_mla_pt2.cpp", "hpu_dsv41_prefill_bmm_pt2.cpp",
                "hpu_dsv41_prefill_paged_index_pt2.cpp", "hpu_dsv41_prefill_main_decode_pt2.cpp",
                "hpu_dsv41_indexed_moe_pt2.cpp", "hpu_dsv41_quant_roundtrip_pt2.cpp", "hpu_dsv41_selected_kv_pt2.cpp",
                "hpu_dsv41_paged_attention_pt2.cpp", "hpu_dsv41_selected_mla_pt2.cpp", "hpu_dsv41_kv_pack_pt2.cpp",
                "hpu_dsv41_kv_norm_rope_pt2.cpp", "hpu_dsv41_ffn_norm_quant_pt2.cpp", "hpu_dsv41_rope_pt2.cpp",
                "hpu_dsv41_prefix_layout_pt2.cpp", "hpu_dsv41_control_gemv_pt2.cpp", "hpu_dsv41_csa2_prep_pt2.cpp",
                "hpu_dsv41_compressor_pair_pt2.cpp", "hpu_dsv41_compressor_batch_pt2.cpp",
                "hpu_dsv41_compressor_batch_gather_pt2.cpp", "hpu_dsv41_decoded_kv_pt2.cpp",
                "hpu_dsv41_fp4_pack_pt2.cpp", "hpu_dsv41_fp8_operands_pt2.cpp", "hpu_dsv41_dense_fp8_pt2.cpp",
                "hpu_dsv41_q_projection_rope_pt2.cpp", "hpu_dsv41_mla_mme_pt2.cpp", "hpu_dsv41_router_top6_pt2.cpp",
                "hpu_dsv41_router_logits_top6_pt2.cpp", "hpu_dsv41_swa_pack_pt2.cpp", "hpu_dsv41_woa_fp8_pt2.cpp",
                "hpu_dsv41_bf16_linear_f32_pt2.cpp", "hpu_dsv41_mhc_gates_pt2.cpp", "hpu_dsv41_index_pt2.cpp",
                "hpu_dsv41_index_keys_pt2.cpp", "hpu_dsv41_reindex_compact_pt2.cpp", "hpu_dsv41_reindex_tile_pt2.cpp",
                "hpu_dsv41_state_rows_pt2.cpp", "hpu_dsv41_index_reduce_pt2.cpp", "hpu_dsv41_expert_n256_q2_gemv_pt2.cpp", "hpu_dsv41_batch_mla_metadata_pt2.cpp",
                "hpu_dsv41_host_wait_pt2.cpp"
            ],
            include_dirs=includes,
            library_dirs=[get_lib_dir()],
            libraries=[f"habana_pytorch2_plugin{_LIB_SUFFIX}", f"habana_pytorch_backend{_LIB_SUFFIX}"],
            extra_compile_args=["-O2", "-std=c++17", "-DFMT_HEADER_ONLY=1", "-DGENERIC_HELPERS"],
        )
    ],
    cmdclass={"build_ext": BuildExtension},
)
