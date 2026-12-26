// SPDX-License-Identifier: Apache-2.0
// Qwen GDN decode convolution: y = SiLU(sum_t w[t] * window[t]) over the window [3 history rows; x] in FP32, and the
// shifted window written back to the request's slot of the taps-major conv pool in place. One index point owns a
// 128-channel tile of one row, so a single row spreads over every TPC.
// Tensors (PyTorch order): x [B, W], pool [slots, 3, W], weight [4, W] (taps-major), indices [B] I32, y [B, W].
// All BF16 inputs share one BF16->FP32 lane order, which the inverse conversion undoes.
// POOL_OUT (gdn_conv_silu_out_bf16_gaudi2.c): the shifted window goes to row store_indices[b] of pool_out, a second
// output (speculative verify: read a request's window from one pool, keep each step's in another).
#ifdef POOL_OUT
void main(tensor x, tensor pool, tensor weight, tensor indices, tensor store_indices, tensor y, tensor pool_out) {
#else
#define pool_out pool
void main(tensor x, tensor pool, tensor weight, tensor indices, tensor y) {
#endif
    const int5 start = get_index_space_offset();
    const int5 end = start + get_index_space_size();
    for (int row = start[1]; row < end[1]; ++row) {
        const int5 index_coord = {row, 0, 0, 0, 0};
        const int slot = s_i32_ld_g(gen_addr(index_coord, indices));
#ifdef POOL_OUT
        const int store_slot = s_i32_ld_g(gen_addr(index_coord, store_indices));
#else
        const int store_slot = slot;
#endif
        for (int tile = start[0]; tile < end[0]; ++tile) {
            const int column = tile * 128;
            int5 history = {column, 0, slot, 0, 0};
            const bfloat128 h0 = v_bf16_ld_tnsr_b(history, pool);
            history[1] = 1;
            const bfloat128 h1 = v_bf16_ld_tnsr_b(history, pool);
            history[1] = 2;
            const bfloat128 h2 = v_bf16_ld_tnsr_b(history, pool);
            const int5 coord = {column, row, 0, 0, 0};
            const bfloat128 current = v_bf16_ld_tnsr_b(coord, x);
            int5 tap = {column, 0, 0, 0, 0};
            const float64_pair_t w0 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(tap, weight));
            tap[1] = 1;
            const float64_pair_t w1 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(tap, weight));
            tap[1] = 2;
            const float64_pair_t w2 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(tap, weight));
            tap[1] = 3;
            const float64_pair_t w3 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(tap, weight));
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
            history[2] = store_slot;
            v_bf16_st_tnsr(history, pool_out, h1);
            history[1] = 1;
            v_bf16_st_tnsr(history, pool_out, h2);
            history[1] = 2;
            v_bf16_st_tnsr(history, pool_out, current);
        }
    }
}
