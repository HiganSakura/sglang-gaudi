// SPDX-License-Identifier: Apache-2.0
// Qwen GDN output norm before the output projection, per 128-wide value head, in FP32 as the reference does:
//   y = (x * rsqrt(mean(x^2) + eps) * w) * gate(z)      gate = sigmoid(z) (GDN_GATE_SILU: z * sigmoid(z))
// rounded to BF16. Tensors (PyTorch order): x [B, V] (the decode output), qkvz [B, >= z_offset + V] (z = its columns
// from z_offset, the input projection's last part), weight [128]; output y [B, V]. All BF16 and through the same
// BF16->FP32 conversion, so their FP32 lanes pair up and the inverse conversion restores the element order.
// Index space [V / 128, B]: a point owns one head of one token.
#include "norm_math_gaudi2.h"

void main(tensor x, tensor qkvz, tensor weight, tensor y, float epsilon, int z_offset, int silu_gate) {
    const int5 start = get_index_space_offset();
    const int5 end = start + get_index_space_size();
    const int5 weight_coord = {0, 0, 0, 0, 0};
    const float64_pair_t w = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(weight_coord, weight));
    for (int row = start[1]; row < end[1]; ++row) {
        for (int head = start[0]; head < end[0]; ++head) {
            const int5 coord = {head * 128, row, 0, 0, 0};
            const int5 z_coord = {z_offset + head * 128, row, 0, 0, 0};
            const bfloat128 xb = v_bf16_ld_tnsr_b(coord, x);
            const bfloat128 zb = v_bf16_ld_tnsr_b(z_coord, qkvz);
            const float64_pair_t v = v_convert_bf16_to_f32_all_b(xb);
            const float64_pair_t z = v_convert_bf16_to_f32_all_b(zb);
            const float64 squares = v.v1 * v.v1 + v.v2 * v.v2;
            const float64 rstd = positive_rsqrt(row_sum(squares) * (1.0f / 128.0f) + epsilon);
            float64 gate1 = v_sigmoid_f32(z.v1);
            float64 gate2 = v_sigmoid_f32(z.v2);
            if (silu_gate) {
                gate1 = z.v1 * gate1;
                gate2 = z.v2 * gate2;
            }
            float64_pair_t out;
            out.v1 = ((v.v1 * rstd) * w.v1) * gate1;
            out.v2 = ((v.v2 * rstd) * w.v2) * gate2;
            v_bf16_st_tnsr(coord, y, v_convert_f32_to_bf16_all_b(out));
        }
    }
}
