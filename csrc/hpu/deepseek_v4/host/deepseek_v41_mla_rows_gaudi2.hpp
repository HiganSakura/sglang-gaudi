// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "gc_interface.h"
#include "tpc_kernel_lib_interface.h"
// The decode MLA softmax for several step rows in one launch (SERVING_PERFORMANCE.md 515).
class DeepseekV41MlaRowsGaudi2 {
public:
    static constexpr const char* softmax_name = "custom_deepseek_v41_mla_softmax_rows_gaudi2";
    tpc_lib_api::GlueCodeReturn GetGcDefinitions(tpc_lib_api::HabanaKernelParams*, tpc_lib_api::HabanaKernelInstantiation*);
};
