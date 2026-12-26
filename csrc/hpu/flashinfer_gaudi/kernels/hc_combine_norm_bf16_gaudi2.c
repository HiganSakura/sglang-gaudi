// SPDX-License-Identifier: Apache-2.0
// Gated-residual hyper-connection (python/sglang/srt/layers/hyperconnection.py GatedResidual), everything before the
// mix's down projection in one node: the previous block's combine
//   hyper = R + out * 2 sigmoid(inject / S)        (per stream; inject = the last S columns of the previous mix's
//                                                   down/inject projection)
// and the mix's Gemma RMSNorm of each stream
//   normed = hyper * rsqrt(mean(hyper^2) + epsilon) * (1 + weight)
// with BF16 rounding where the eager graph rounds (every combine op, the norm's output).
//
//   residual [T, S*H] BF16, out [T, H] BF16, projected [T, L + S] BF16, weight [S*H] BF16
//   -> hyper [T, S*H] BF16, normed [T, S*H] BF16
// HC_NORM_ONLY (hc_norm_bf16_gaudi2.c): no combine; the input is hyper itself and normed the only output.
//
// A point owns a (stream, token): H <= 4096, a multiple of 128.
#include "norm_math_gaudi2.h"

static inline float64 bf16_round(float64 value)
{
    float64_pair_t pair;
    pair.v1 = value;
    pair.v2 = value;
    return v_convert_bf16_to_f32_all_b(v_convert_f32_to_bf16_all_b(pair)).v1;
}

#ifdef HC_NORM_ONLY
void main(tensor hyper, tensor weight, tensor normed, float epsilon, float inverse_hidden, float inverse_streams,
          int hidden)
#else
void main(tensor residual, tensor out, tensor projected, tensor weight, tensor hyper, tensor normed, float epsilon,
          float inverse_hidden, float inverse_streams, int hidden)
#endif
{
    const int5 begin = get_index_space_offset();
    const int5 end = begin + get_index_space_size();
#ifndef HC_NORM_ONLY
    const int lowrank = get_dim_size(projected, 0) - get_dim_size(normed, 0) / hidden;
#endif
    const int tiles = hidden / 128;
    bfloat128 cached[32];

    for (int token = begin[1]; token < end[1]; ++token) {
        for (int stream = begin[0]; stream < end[0]; ++stream) {
            const int base = stream * hidden;
#ifndef HC_NORM_ONLY
            const int5 inject_coord = {lowrank + stream, token, 0, 0, 0};
            float64 gate = s_convert_bf16_to_f32(s_bf16_ld_g(gen_addr(inject_coord, projected)));
            gate = bf16_round(gate * inverse_streams);
            gate = bf16_round(v_sigmoid_f32(gate));
            gate = gate + gate;
#endif
            float64 squares0 = 0, squares1 = 0;
            for (int tile = 0; tile < tiles; ++tile) {
                const int5 coord = {base + 128 * tile, token, 0, 0, 0};
#ifdef HC_NORM_ONLY
                const bfloat128 value = v_bf16_ld_tnsr_b(coord, hyper);
#else
                const int5 out_coord = {128 * tile, token, 0, 0, 0};
                const bfloat128 r_bf16 = v_bf16_ld_tnsr_b(coord, residual);
                const bfloat128 o_bf16 = v_bf16_ld_tnsr_b(out_coord, out);
                float64_pair_t r = v_convert_bf16_to_f32_all_b(r_bf16);
                const float64_pair_t o = v_convert_bf16_to_f32_all_b(o_bf16);
                r.v1 = r.v1 + bf16_round(o.v1 * gate);
                r.v2 = r.v2 + bf16_round(o.v2 * gate);
                const bfloat128 value = v_convert_f32_to_bf16_all_b(r);
                v_bf16_st_tnsr(coord, hyper, value);
#endif
                cached[tile] = value;
                const float64_pair_t h = v_convert_bf16_to_f32_all_b(value);
                squares0 = v_f32_mac_b(h.v1, h.v1, squares0);
                squares1 = v_f32_mac_b(h.v2, h.v2, squares1);
            }
            const float64 rrms = positive_rsqrt(row_sum(squares0 + squares1) * inverse_hidden + epsilon);
            for (int tile = 0; tile < tiles; ++tile) {
                const int5 coord = {base + 128 * tile, token, 0, 0, 0};
                const int5 weight_coord = {base + 128 * tile, 0, 0, 0, 0};
                float64_pair_t h = v_convert_bf16_to_f32_all_b(cached[tile]);
                const float64_pair_t w = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(weight_coord, weight));
                h.v1 = (h.v1 * rrms) * (1.0f + w.v1);
                h.v2 = (h.v2 * rrms) * (1.0f + w.v2);
                v_bf16_st_tnsr(coord, normed, v_convert_f32_to_bf16_all_b(h));
            }
        }
    }
}
