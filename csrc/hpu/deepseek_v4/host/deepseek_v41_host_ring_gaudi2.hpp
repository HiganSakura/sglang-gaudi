// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "tpc_kernel_lib_interface.h"

// Rings a decode layer's doorbell with the publish kernel's sequence number, after the publish completed.
class DeepseekV41HostRingGaudi2 {
public:
    static constexpr const char* name = "custom_deepseek_v41_host_ring_gaudi2";

    tpc_lib_api::GlueCodeReturn GetKernelName(char kernelName[tpc_lib_api::MAX_NODE_NAME]);
    tpc_lib_api::GlueCodeReturn GetGcDefinitions(
        tpc_lib_api::HabanaKernelParams* in, tpc_lib_api::HabanaKernelInstantiation* out);
};
