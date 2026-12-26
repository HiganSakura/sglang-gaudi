// SPDX-License-Identifier: Apache-2.0
// Qwen GDN decode front end in one kernel: the conv step of gdn_conv_silu_bf16_gaudi2.c (y = SiLU(sum_t w[t] *
// window[t]) over [3 history rows; x] in FP32, the shifted window written back to the request's slot of the
// taps-major conv pool in place) and the gating of the same token:
//   decay = exp(-exp(A_log) * softplus(a + dt_bias))   (softplus threshold 20) FP32
//   beta  = sigmoid(b)                                  rounded to BF16
// Tensors (PyTorch order): qkvz [B, >= W] (x = its first W columns, the input projection's q|k|v), pool [layers, slots,
// 3, W] (every layer's windows; an index names layer * slots + slot, so the graph takes the pool itself, not a view),
// weight [4, W] (taps-major), indices [B] I32, ba [B, 2 HV] (b | a), neg_exp_a [HV] F32 (-exp(A_log)), dt_bias [HV]
// F32; outputs y [B, W] BF16, decay [B, HV] F32, beta [B, HV] BF16. HV <= 64.
// Index space [W / 128 + 1, B]: tile W / 128 of a row does its gating, the others one 128-channel conv tile each.

// The native all-lanes BF16->FP32 conversion keeps Gaudi's dual-group order; gdn_packed_decode_f32_gaudi2.c's
// repack gives FP32 lanes [0:64] and [64:128] in element order, which F32 tensors need.
static inline float64_pair_t bf16_to_f32_linear(bfloat128 input) {
    bfloat128_pair_t unpacked;
    unpacked.v1 = v_bf16_unpack_b(input,
                                  ((e_group_0) << 8) | ((e_every_second_element) << 9) | ((e_lower_half_group) << 10),
                                  unpacked.v1);
    unpacked.v2 = v_bf16_unpack_b(input,
                                  ((e_group_1) << 8) | ((e_every_second_element) << 9) | ((e_lower_half_group) << 10),
                                  unpacked.v2);
    const bfloat128 first_groups = unpacked.v1;
    unpacked.v1 = v_bf16_mov_dual_group_b(unpacked.v2, 0xFFFFFFFF, 0, 1, MkWr(1, 1), unpacked.v1);
    unpacked.v1 = v_bf16_mov_dual_group_b(first_groups, 0xFFFFFFFF, 1, 2, MkWr(1, 1), unpacked.v1);
    unpacked.v1 = v_bf16_mov_dual_group_b(unpacked.v2, 0xFFFFFFFF, 1, 3, MkWr(1, 1), unpacked.v1);
    unpacked.v2 = v_bf16_mov_dual_group_b(first_groups, 0xFFFFFFFF, 2, 0, MkWr(1, 1), unpacked.v2);
    unpacked.v2 = v_bf16_mov_dual_group_b(unpacked.v2, 0xFFFFFFFF, 2, 1, MkWr(1, 1), unpacked.v2);
    unpacked.v2 = v_bf16_mov_dual_group_b(first_groups, 0xFFFFFFFF, 3, 2, MkWr(1, 1), unpacked.v2);
    const float64_pair_t first = v_convert_bf16_to_f32_all_b(unpacked.v1);
    const float64_pair_t second = v_convert_bf16_to_f32_all_b(unpacked.v2);
    float64_pair_t result;
    result.v1 = first.v1;
    result.v2 = second.v1;
    return result;
}

void main(tensor qkvz, tensor pool, tensor weight, tensor indices, tensor ba, tensor neg_exp_a, tensor dt_bias,
          tensor y, tensor decay, tensor beta) {
    const int5 start = get_index_space_offset();
    const int5 end = start + get_index_space_size();
    const int tiles = get_dim_size(pool, 0) / 128;
    const int slots = get_dim_size(pool, 2);
    const int heads = get_dim_size(ba, 0) / 2;
    for (int row = start[1]; row < end[1]; ++row) {
        const int5 index_coord = {row, 0, 0, 0, 0};
        const int index = s_i32_ld_g(gen_addr(index_coord, indices));
        const int slot = index % slots;
        const int layer = index / slots;
        for (int tile = start[0]; tile < end[0]; ++tile) {
            if (tile == tiles) {
                // b in the native order (sigmoid is lane-wise, the inverse conversion restores it).
                const int5 b_coord = {0, row, 0, 0, 0};
                float64_pair_t gate = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(b_coord, ba));
                gate.v1 = v_sigmoid_f32(gate.v1);
                gate.v2 = v_sigmoid_f32(gate.v2);
                v_bf16_st_tnsr(b_coord, beta, v_convert_f32_to_bf16_all_b(gate));
                // a in element order, next to the F32 parameters (lanes >= HV read zero padding, store clipped).
                const int5 a_coord = {heads, row, 0, 0, 0};
                const float64 a = bf16_to_f32_linear(v_bf16_ld_tnsr_b(a_coord, ba)).v1;
                const int5 head_coord = {0, 0, 0, 0, 0};
                const float64 x = a + v_f32_ld_tnsr_b(head_coord, dt_bias);
                const float64 softplus = v_f32_sel_grt_f32_b(x, 20.0f, x, v_log_f32(1.0f + v_exp_f32(x)));
                const float64 g = v_f32_ld_tnsr_b(head_coord, neg_exp_a) * softplus;
                v_f32_st_tnsr(b_coord, decay, v_exp_f32(g));
                continue;
            }
            const int column = tile * 128;
            int5 history = {column, 0, slot, layer, 0};
            const bfloat128 h0 = v_bf16_ld_tnsr_b(history, pool);
            history[1] = 1;
            const bfloat128 h1 = v_bf16_ld_tnsr_b(history, pool);
            history[1] = 2;
            const bfloat128 h2 = v_bf16_ld_tnsr_b(history, pool);
            const int5 coord = {column, row, 0, 0, 0};
            const bfloat128 current = v_bf16_ld_tnsr_b(coord, qkvz);
            int5 tap = {column, 0, 0, 0, 0};
            const bfloat128 w0b = v_bf16_ld_tnsr_b(tap, weight);
            tap[1] = 1;
            const bfloat128 w1b = v_bf16_ld_tnsr_b(tap, weight);
            tap[1] = 2;
            const bfloat128 w2b = v_bf16_ld_tnsr_b(tap, weight);
            tap[1] = 3;
            const bfloat128 w3b = v_bf16_ld_tnsr_b(tap, weight);
            const float64_pair_t w0 = v_convert_bf16_to_f32_all_b(w0b);
            const float64_pair_t w1 = v_convert_bf16_to_f32_all_b(w1b);
            const float64_pair_t w2 = v_convert_bf16_to_f32_all_b(w2b);
            const float64_pair_t w3 = v_convert_bf16_to_f32_all_b(w3b);
            const float64_pair_t a0 = v_convert_bf16_to_f32_all_b(h0);
            const float64_pair_t a1 = v_convert_bf16_to_f32_all_b(h1);
            const float64_pair_t a2 = v_convert_bf16_to_f32_all_b(h2);
            const float64_pair_t a3 = v_convert_bf16_to_f32_all_b(current);
            float64_pair_t sum;
            sum.v1 = ((a0.v1 * w0.v1 + a1.v1 * w1.v1) + a2.v1 * w2.v1) + a3.v1 * w3.v1;
            sum.v2 = ((a0.v2 * w0.v2 + a1.v2 * w1.v2) + a2.v2 * w2.v2) + a3.v2 * w3.v2;
            float64_pair_t activated;
            activated.v1 = sum.v1 * v_sigmoid_f32(sum.v1);
            activated.v2 = sum.v2 * v_sigmoid_f32(sum.v2);
            v_bf16_st_tnsr(coord, y, v_convert_f32_to_bf16_all_b(activated));
            history[1] = 0;
            v_bf16_st_tnsr(history, pool, h1);
            history[1] = 1;
            v_bf16_st_tnsr(history, pool, h2);
            history[1] = 2;
            v_bf16_st_tnsr(history, pool, current);
        }
    }
}
