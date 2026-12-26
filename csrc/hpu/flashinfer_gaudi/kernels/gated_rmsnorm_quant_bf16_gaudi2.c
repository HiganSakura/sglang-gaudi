// SPDX-License-Identifier: Apache-2.0
// Qwen GDN output norm and the row quantization of its result in one pass: per 128-wide head,
// rmsnorm(x) * w * gate with the gate already SiLU(z), rounded to BF16; then FP8 rows and their scales, as
// silu_mul_quant does. One index point owns a row; the BF16 results stay in VLM between the two passes.
// All three inputs are BF16 and go through the same BF16->FP32 conversion, so their FP32 lanes pair up and the
// inverse conversion restores the element order. The lookup rsqrt (one instruction a head instead of Newton steps)
// leaves 16 KB of VLM: the row cache holds 64 heads (8192 columns), enough for Qwen's 48.
#define FLASHINFER_NORM_USE_LOOKUP_RSQRT
#include "norm_math_gaudi2.h"

static inline float64 round_bf16(float64 value) {
    float64_pair_t pair;
    pair.v1 = value;
    pair.v2 = value;
    return v_convert_bf16_to_f32_all_b(v_convert_f32_to_bf16_all_b(pair)).v1;
}

static inline float64 reciprocal_without_lookup(float64 value) {
    float64 estimate = as_float64((int64)0x7ef311c3 - as_int64(value));
    estimate = estimate * (2.0f - value * estimate);
    estimate = estimate * (2.0f - value * estimate);
    estimate = estimate * (2.0f - value * estimate);
    return v_f32_sel_eq_f32_b(value, as_float64((int64)0x7f800000), 0.0f, estimate);
}

static inline float64 row_max_without_lookup(float64 value) {
    value = v_f32_max_b(value, v_f32_mov_dual_group_all_b(value, 0xffffffff, 1, 0, 3, 2, MkWrA(3, 3, 3, 3), 0));
    value = v_f32_max_b(value, v_f32_mov_dual_group_all_b(value, 0xffffffff, 2, 3, 0, 1, MkWrA(3, 3, 3, 3), 0));
    value = v_f32_max_b(value, v_f32_mov_group_b(value, 0xffffffff, 63, 0));
    float64 result = 0;
    #pragma loop_unroll(8)
    for (int lane = 0; lane < 8; ++lane) {
        const uchar256 broadcast = 0x80 | lane;
        result = v_f32_max_b(result, v_f32_shuffle_b(value, broadcast, 0, value));
    }
    return result;
}

void main(tensor input, tensor gate, tensor weight, tensor quantized, tensor scales, float epsilon, float inverse_head) {
    const int5 start = get_index_space_offset();
    const int5 end = start + get_index_space_size();
    const int heads = get_dim_size(input, 0) / 128;
    const int5 weight_coord = {0, 0, 0, 0, 0};
    const float64_pair_t w = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(weight_coord, weight));
    bfloat128 gated[64];
    for (int row = start[0]; row < end[0]; ++row) {
        float64 maximum = 0;
        #pragma loop_unroll(2) pipelined taken
        for (int head = 0; head < heads; ++head) {
            const int5 coord = {head * 128, row, 0, 0, 0};
            const float64_pair_t x = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(coord, input));
            const float64_pair_t g = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(coord, gate));
            const float64 rrms = positive_rsqrt(row_sum(x.v1 * x.v1 + x.v2 * x.v2) * inverse_head + epsilon);
            float64_pair_t out;
            out.v1 = x.v1 * rrms * w.v1 * g.v1;
            out.v2 = x.v2 * rrms * w.v2 * g.v2;
            const bfloat128 value = v_convert_f32_to_bf16_all_b(out);
            gated[head] = value;
            const float64_pair_t rounded = v_convert_bf16_to_f32_all_b(value);
            maximum = v_f32_max_b(maximum, v_f32_abs_b(rounded.v1));
            maximum = v_f32_max_b(maximum, v_f32_abs_b(rounded.v2));
        }
        maximum = row_max_without_lookup(maximum);
        const float64 scale = round_bf16(round_bf16(maximum + 1.0e-8f) * (float)(bf16)(1.0f / 240.0f));
        const float64 inverse = round_bf16(reciprocal_without_lookup(scale));
        const int5 scale_coord = {0, row, 0, 0, 0};
        v_f32_st_tnsr(scale_coord, scales, scale);
        #pragma loop_unroll(2) pipelined taken
        for (int head = 0; head < heads; ++head) {
            const float64_pair_t fp32 = v_convert_bf16_to_f32_all_b(gated[head]);
            minifloat256 packed = 0;
            packed = v_convert_f32_to_f8_b(round_bf16(fp32.v1 * inverse), 0, SW_CLIP_FP, packed);
            packed = v_convert_f32_to_f8_b(round_bf16(fp32.v2 * inverse), 2, SW_CLIP_FP, packed);
            const minifloat256 sparse = packed;
            packed = v_f8_pack_b(sparse, SW_GROUP_0 | SW_STRIDE_2, (minifloat256)0);
            packed = v_f8_pack_b(sparse, SW_GROUP_1 | SW_STRIDE_2, packed);
            packed = v_f8_mov_dual_group_pack_b(packed, SW_PACK21, (minifloat256)0);
            const int5 coord = {head * 128, row, 0, 0, 0};
            v_f8_st_tnsr_partial(coord, quantized, packed, 127, 0);
        }
    }
}
