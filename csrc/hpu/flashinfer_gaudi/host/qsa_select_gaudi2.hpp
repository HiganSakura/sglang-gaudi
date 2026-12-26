// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "gc_interface.h"
#include "tpc_kernel_lib_interface.h"

struct QsaSelectGaudi2 {
    // emit: pass 2; mask: pass 1 with the threshold given (kernels/qsa_select_mask_gaudi2.c); neither: pass 1.
    explicit QsaSelectGaudi2(bool emit, bool mask = false) : emit_(emit), mask_(mask) {}
    tpc_lib_api::GlueCodeReturn GetGcDefinitions(
        tpc_lib_api::HabanaKernelParams* inDefs,
        tpc_lib_api::HabanaKernelInstantiation* outDefs);

private:
    bool emit_;
    bool mask_;
};

// kernels/qsa_select_emit_sparse_gaudi2.c: lengths, positions, seq_lengths, known [B, *], above / at [B, S],
// summary [B, S / 16], superblocks [B, S], token_slots (all I32) -> out [B, 4K + 3] I32; index space [B].
struct QsaSelectEmitSparseGaudi2 {
    tpc_lib_api::GlueCodeReturn GetGcDefinitions(
        tpc_lib_api::HabanaKernelParams* inDefs,
        tpc_lib_api::HabanaKernelInstantiation* outDefs);
};
