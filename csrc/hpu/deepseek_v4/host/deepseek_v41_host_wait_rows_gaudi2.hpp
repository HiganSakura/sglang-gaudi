// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "tpc_kernel_lib_interface.h"

// Waits in the decode step until the host has answered (flag >= target), then adds the host's rows to the card's.
class DeepseekV41HostWaitRowsGaudi2 {
public:
    static constexpr const char* name = "custom_deepseek_v41_host_wait_rows_bf16_gaudi2";

    tpc_lib_api::GlueCodeReturn GetKernelName(char kernelName[tpc_lib_api::MAX_NODE_NAME]);
    tpc_lib_api::GlueCodeReturn GetGcDefinitions(
        tpc_lib_api::HabanaKernelParams* in,
        tpc_lib_api::HabanaKernelInstantiation* out);
};
