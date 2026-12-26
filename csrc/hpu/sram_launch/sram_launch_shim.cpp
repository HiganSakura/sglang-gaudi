// SPDX-License-Identifier: Apache-2.0
// LD_PRELOAD shim: lets synLaunch bind persistent tensors in the card's SRAM. libSynapse 1.24.1's launch-time patcher
// refuses any section outside [DRAM base, DRAM base + size) (RecipePatchProcessor::_isOutOfRange, an exported symbol
// the library calls through its PLT); this definition accepts every address. The caller owns the SRAM ranges it
// binds: a recipe bound there is compiled with no SRAM of its own, and no other launch or collective runs meanwhile.
#include <cstdint>

struct SingleAddrRange;

extern "C" bool _ZN20RecipePatchProcessor13_isOutOfRangeEmmPK15SingleAddrRange(uint64_t, uint64_t,
                                                                               const SingleAddrRange*) {
    return false;
}
