// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "tpc_kernel_lib_interface.h"

// Publishes a decode layer's MoE rows to the host's mailbox, the sequence number last; returns it as a token.
class DeepseekV41HostPublishGaudi2 {
public:
    static constexpr const char* name = "custom_deepseek_v41_host_publish_gaudi2";

    tpc_lib_api::GlueCodeReturn GetKernelName(char kernelName[tpc_lib_api::MAX_NODE_NAME]);
    tpc_lib_api::GlueCodeReturn GetGcDefinitions(
        tpc_lib_api::HabanaKernelParams* in,
        tpc_lib_api::HabanaKernelInstantiation* out);
};
