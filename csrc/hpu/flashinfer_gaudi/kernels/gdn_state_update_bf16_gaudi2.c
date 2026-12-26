// SPDX-License-Identifier: Apache-2.0
/**********************************************************************
Copyright (c) 2026 Habana Labs. All rights reserved.

Redistribution and use in source and binary forms, with or without
modification, are permitted provided that the conditions in the project
license are met.
********************************************************************/

// The rank-1 half of a GDN decode step on a BF16 state pool, S = d S + delta k^T, in place; the dot products S.k and
// S.q run on the MME before it, so this pass only streams each state row once. A point owns 64 value rows of one
// head of one request. k and the row share the raw BF16->FP32 lane order, so the update needs no lane permutation.
// It also copies the step's precomputed FP32 output through, which orders the graph's consumers after the update.

void main(
    tensor state_cache,
    tensor key,
    tensor delta,
    tensor decay,
    tensor state_indices,
    tensor out_in,
    tensor output)
{
    const int5 index_start = get_index_space_offset();
    const int5 index_end = get_index_space_size() + index_start;
    const int state_slots = get_dim_size(state_cache, 3);
    const int state_layers = get_dim_size(state_cache, 4);

    for (int batch = index_start[3]; batch < index_end[3]; ++batch) {
        int5 index_coords = {batch, 0, 0, 0, 0};
        const int state_index = s_i32_ld_g(gen_addr(index_coords, state_indices));
        const int state_slot = state_index % state_slots;
        const int state_layer = state_index / state_slots;
        const bool valid_slot = state_index >= 0 && state_layer < state_layers;

        for (int value_head = index_start[2]; value_head < index_end[2]; ++value_head) {
            for (int row_block = index_start[1]; row_block < index_end[1]; ++row_block) {
                const int value_start = row_block * 64;
                int5 out_coords = {value_start, value_head, batch, 0, 0};
                v_f32_st_tnsr(out_coords, output, v_f32_ld_tnsr_b(out_coords, out_in));
                if (!valid_slot) {
                    continue;
                }

                int5 key_coords = {0, value_head, batch, 0, 0};
                const float64_pair_t k_f32 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(key_coords, key));
                int5 scalar_coords = {value_head, batch, 0, 0, 0};
                const float64 decay_value = s_f32_ld_g(gen_addr(scalar_coords, decay));

                #pragma loop_unroll(4) pipelined taken
                for (int value_row = value_start; value_row < value_start + 64; ++value_row) {
                    int5 delta_coords = {value_row, value_head, batch, 0, 0};
                    const float64 delta_value = s_f32_ld_g(gen_addr(delta_coords, delta));
                    int5 state_coords = {0, value_row, value_head, state_slot, state_layer};
                    const float64_pair_t row = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(state_coords, state_cache));
                    float64_pair_t updated;
                    updated.v1 = v_f32_mac_b(k_f32.v1, delta_value, row.v1 * decay_value);
                    updated.v2 = v_f32_mac_b(k_f32.v2, delta_value, row.v2 * decay_value);
                    v_bf16_st_tnsr(state_coords, state_cache, v_convert_f32_to_bf16_all_b(updated));
                }
            }
        }
    }
}
