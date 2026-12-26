// SPDX-License-Identifier: Apache-2.0
/**********************************************************************
Copyright (c) 2026 Habana Labs. All rights reserved.

Redistribution and use in source and binary forms, with or without
modification, are permitted provided that the conditions in the project
license are met.
********************************************************************/

// BF16-state variant of gdn_packed_decode_f32_gaudi2.c (generated from it, keep in step). The state row and the q/k
// vectors use the same raw BF16->FP32 lane order, which the dot products and the rank-1 update do not care about,
// and the row is converted back with the inverse, so memory keeps the [.., V, K] element order.
//
// Single-token Qwen GDN decode for Gaudi2. Each index-space point owns 32
// value rows for one value head and one request. Q/K remain grouped instead
// of being materialized once per value head. The state is one layer's
// [slots, HV, V, K] pool or every layer's [layers, slots, HV, V, K] pool; an
// index names layer * slots + slot, so a compiled graph can update the
// stacked pool in place instead of a view of it.
float64_pair_t bf16_to_f32_linear(bfloat128 input)
{
    // The native all-lanes conversion preserves Gaudi dual-group ordering,
    // while the recurrent state rows are linear in K. Repack the two 64-wide
    // FP32 vectors into logical [0:64] and [64:128] order.
    bfloat128_pair_t unpacked;
    unpacked.v1 = v_bf16_unpack_b(
        input,
        ((e_group_0) << 8) | ((e_every_second_element) << 9) |
            ((e_lower_half_group) << 10),
        unpacked.v1);
    unpacked.v2 = v_bf16_unpack_b(
        input,
        ((e_group_1) << 8) | ((e_every_second_element) << 9) |
            ((e_lower_half_group) << 10),
        unpacked.v2);

    const bfloat128 first_groups = unpacked.v1;
    unpacked.v1 = v_bf16_mov_dual_group_b(
        unpacked.v2, 0xFFFFFFFF, 0, 1, MkWr(1, 1), unpacked.v1);
    unpacked.v1 = v_bf16_mov_dual_group_b(
        first_groups, 0xFFFFFFFF, 1, 2, MkWr(1, 1), unpacked.v1);
    unpacked.v1 = v_bf16_mov_dual_group_b(
        unpacked.v2, 0xFFFFFFFF, 1, 3, MkWr(1, 1), unpacked.v1);

    unpacked.v2 = v_bf16_mov_dual_group_b(
        first_groups, 0xFFFFFFFF, 2, 0, MkWr(1, 1), unpacked.v2);
    unpacked.v2 = v_bf16_mov_dual_group_b(
        unpacked.v2, 0xFFFFFFFF, 2, 1, MkWr(1, 1), unpacked.v2);
    unpacked.v2 = v_bf16_mov_dual_group_b(
        first_groups, 0xFFFFFFFF, 3, 2, MkWr(1, 1), unpacked.v2);

    const float64_pair_t first = v_convert_bf16_to_f32_all_b(unpacked.v1);
    const float64_pair_t second = v_convert_bf16_to_f32_all_b(unpacked.v2);
    float64_pair_t result;
    result.v1 = first.v1;
    result.v2 = second.v1;
    return result;
}

void main(
    tensor state_cache,
    tensor packed_qkv,
    tensor decay,
    tensor beta,
    tensor state_indices,
#ifdef POOL_OUT
    // gdn_packed_decode_out_bf16state_gaudi2.c: the updated state goes to row store_indices[b] of state_store, a
    // second output (speculative verify: read a request's state from one pool, keep each step's in another).
    tensor store_indices,
#endif
    tensor output
#ifdef POOL_OUT
    , tensor state_store
#endif
    )
{
#ifndef POOL_OUT
#define state_store state_cache
#endif
    const uchar256 broadcast_lane_zero = 0x80;
    const int5 index_start = get_index_space_offset();
    const int5 index_end = get_index_space_size() + index_start;
    const int key_dim = 128;
    const int value_dim = 128;
    const int value_heads = get_dim_size(state_cache, 2);
    const int state_slots = get_dim_size(state_cache, 3);
    const int state_layers = get_dim_size(state_cache, 4);
    const int packed_width = get_dim_size(packed_qkv, 0);
    const int key_heads = (packed_width - value_heads * value_dim) / (2 * key_dim);
    const int head_repeat = value_heads / key_heads;
    const int key_offset = key_heads * key_dim;
    const int value_offset = 2 * key_offset;
    const float q_scale = 0.08838834764831845f;

    for (int batch = index_start[3]; batch < index_end[3]; ++batch) {
        int5 index_coords = {batch, 0, 0, 0, 0};
        const int state_index = s_i32_ld_g(gen_addr(index_coords, state_indices));
        const int state_slot = state_index % state_slots;
        const int state_layer = state_index / state_slots;
        const bool valid_slot = state_index >= 0 && state_layer < state_layers;
#ifdef POOL_OUT
        const int store_index = s_i32_ld_g(gen_addr(index_coords, store_indices));
        const int store_slots = get_dim_size(state_store, 3);
        const int store_slot = store_index % store_slots;
        const int store_layer = store_index / store_slots;
#else
        const int store_slot = state_slot;
        const int store_layer = state_layer;
#endif

        for (int value_head = index_start[2]; value_head < index_end[2]; ++value_head) {
            const int value_start = index_start[1] * 32;
            const int value_end = index_end[1] * 32;
            if (!valid_slot) {
                for (int value_row = value_start; value_row < value_end; ++value_row) {
                    int5 output_coords = {value_row, value_head, batch, 0, 0};
                    const bfloat128 zero = 0.0f;
                    v_bf16_st_tnsr_partial(output_coords, output, zero, 0, 0);
                }
                continue;
            }

            const int key_head = value_head / head_repeat;
            int5 packed_coords = {key_head * key_dim, batch, 0, 0, 0};
            const bfloat128 q_bf16 = v_bf16_ld_tnsr_b(packed_coords, packed_qkv);
            packed_coords[0] = key_offset + key_head * key_dim;
            const bfloat128 k_bf16 = v_bf16_ld_tnsr_b(packed_coords, packed_qkv);
            const float64_pair_t q_f32 = v_convert_bf16_to_f32_all_b(q_bf16);
            const float64_pair_t k_f32 = v_convert_bf16_to_f32_all_b(k_bf16);
            float64 q_lo = q_f32.v1;
            float64 q_hi = q_f32.v2;
            float64 k_lo = k_f32.v1;
            float64 k_hi = k_f32.v2;

            float64 q_norm = v_f32_mac_b(q_lo, q_lo, q_hi * q_hi);
            q_norm = v_f32_reduce_add(q_norm);
            q_norm = v_f32_shuffle_b(q_norm, broadcast_lane_zero, 0, q_norm);
            q_norm = v_rsqrt_f32(q_norm + 1e-6f) * q_scale;
            q_lo = q_lo * q_norm;
            q_hi = q_hi * q_norm;

            float64 k_norm = v_f32_mac_b(k_lo, k_lo, k_hi * k_hi);
            k_norm = v_f32_reduce_add(k_norm);
            k_norm = v_f32_shuffle_b(k_norm, broadcast_lane_zero, 0, k_norm);
            k_norm = v_rsqrt_f32(k_norm + 1e-6f);
            k_lo = k_lo * k_norm;
            k_hi = k_hi * k_norm;

            int5 scalar_coords = {value_head, batch, 0, 0, 0};
            const float64 decay_value = s_f32_ld_g(gen_addr(scalar_coords, decay));
            const bf16 beta_bf16 = s_bf16_ld_g(gen_addr(scalar_coords, beta));
            const float64 beta_value = (float)beta_bf16;

            // out = q . (d S + delta k) = d (q . S) + delta (q . k): both row reductions read the loaded row, so
            // neither waits on the other or on the update.
            float64 qk = v_f32_mac_b(q_lo, k_lo, q_hi * k_hi);
            qk = v_f32_reduce_add(qk);
            qk = v_f32_shuffle_b(qk, broadcast_lane_zero, 0, qk);

            // Rows are independent: unrolled and pipelined, one row's reductions overlap the next row's loads.
            #pragma loop_unroll(4) pipelined taken
            for (int value_row = value_start; value_row < value_end; ++value_row) {
                int5 state_coords = {0, value_row, value_head, state_slot, state_layer};
                const float64_pair_t state_f32 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(state_coords, state_cache));
                float64 state_lo = state_f32.v1;
                float64 state_hi = state_f32.v2;

                int5 value_coords = {value_offset + value_head * value_dim + value_row, batch, 0, 0, 0};
                const bf16 value_bf16 = s_bf16_ld_g(gen_addr(value_coords, packed_qkv));
                const float64 v_value = (float)value_bf16;

                float64 sk = state_lo * k_lo;
                sk = v_f32_mac_b(state_hi, k_hi, sk);
                float64 sq = state_lo * q_lo;
                sq = v_f32_mac_b(state_hi, q_hi, sq);
                sk = v_f32_reduce_add(sk);
                sq = v_f32_reduce_add(sq);
                sk = v_f32_shuffle_b(sk, broadcast_lane_zero, 0, sk);
                const float64 delta = (v_value - sk * decay_value) * beta_value;
                const float64 out_value = v_f32_mac_b(sq, decay_value, delta * qk);

                state_lo = v_f32_mac_b(k_lo, delta, state_lo * decay_value);
                state_hi = v_f32_mac_b(k_hi, delta, state_hi * decay_value);

                // The PyTorch schema marks state_cache mutable, so graph
                // functionalization preserves the dependency without a full
                // recurrent-state output allocation.
                float64_pair_t state_out;
                state_out.v1 = state_lo;
                state_out.v2 = state_hi;
                const int5 store_coords = {0, value_row, value_head, store_slot, store_layer};
                v_bf16_st_tnsr(store_coords, state_store, v_convert_f32_to_bf16_all_b(state_out));

                int5 output_coords = {value_row, value_head, batch, 0, 0};
                float64_pair_t output_f32;
                output_f32.v1 = out_value;
                output_f32.v2 = out_value;
                const bfloat128 output_bf16 = v_convert_f32_to_bf16_all_b(output_f32);
                v_bf16_st_tnsr_partial(output_coords, output, output_bf16, 0, 0);
            }
        }
    }
}
