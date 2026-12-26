/**********************************************************************
Copyright (c) 2026 Habana Labs. All rights reserved.

Redistribution and use in source and binary forms, with or without
modification, are permitted provided that the conditions in the project
license are met.
********************************************************************/

// The decode step's wait for the host: spin until the host's DMA has set flag[0] to target[0], then add the rows the
// host wrote before it to the card's own. Every load of host-written memory bypasses the data cache (SW_L0CS); a cached
// load of the flag never sees the DMA. A spin that reaches the cap writes NaN rows, so a lost answer fails the step.
// The target is the publish kernel's token and `card` is the card's expert output: the wait runs after both, so it
// neither spins before the host can answer nor holds the TPCs ahead of the card's experts.
//   flag:   int32[64] in HBM, written by the host after the rows.
//   target: int32[64]: [0] this step's sequence number (the publish token); 0 when nothing was published (the card
//           held every routed expert), and the card's rows pass through without a wait.
//   rows:   bf16 [5120, R] in HBM, written by the host; card: bf16 [5120, R]; output: card + rows.
#define WAIT_ROWS_VECTOR_WIDTH 128
// ~0.6 us a load: about 0.2 s (measured: 4,000,000 iterations ran 2.38 s and returned NaN rows with the device
// intact). A layer's answer is ~0.3-0.6 ms, a cold expert tens of ms. The cap bounds a step whose host has gone quiet to
// ~8 s over 40 layers: at the old 2.5 s a layer such a step outlasted the runtime's watchdog and the device was killed
// ("Compute or dma timeout", three times on 2026-11-08) instead of the step failing with NaN rows.
#define WAIT_ROWS_CAP 350000

void main(tensor flag, tensor target, tensor rows, tensor card, tensor output)
{
    const int5 origin = {0, 0, 0, 0, 0};
    const int wanted = s_i32_ld_g(gen_addr(origin, target), SW_L0CS);
    __global__ void* address = gen_addr(origin, flag);
    const bool published = wanted > 0;
    int iterations = 0;
    int seen = published ? s_i32_ld_g(address, SW_L0CS) : 0;
    while (published && seen < wanted && iterations < WAIT_ROWS_CAP) {
        // The load intrinsic reads as pure, so the loop needs an instruction with an effect or it folds into one load
        // and a compare; inline asm crashes the compiler's object emission.
        cache_invalidate(SW_D | SW_SB | SW_RST_D_PREF);
        seen = s_i32_ld_g(address, SW_L0CS);
        ++iterations;
    }
    // The rows' loads stay below the wait: they read lines the host has just written.
    cache_invalidate(SW_D | SW_SB | SW_RST_D_PREF);
    const bool answered = seen >= wanted;
    const bfloat128 lost = v_bf16_mov_b(as_bfloat((short)0x7FC0));

    const int5 index_start = get_index_space_offset();
    const int5 index_end = get_index_space_size() + index_start;
    for (int row = index_start[1]; row < index_end[1]; ++row) {
        for (int block = index_start[0]; block < index_end[0]; ++block) {
            const int5 coords = {block * WAIT_ROWS_VECTOR_WIDTH, row, 0, 0, 0};
            const bfloat128 own = v_bf16_ld_tnsr_b(coords, card);
            const bfloat128 value = !published ? own
                : answered ? v_bf16_add_b(own, v_bf16_ld_tnsr_b(coords, rows, SW_L0CS)) : lost;
            v_bf16_st_tnsr(coords, output, value);
        }
    }
}
