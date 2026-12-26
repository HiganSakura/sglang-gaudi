// SPDX-License-Identifier: Apache-2.0
// Decode MoE between the two in-place GEMVs (moe_fp8_gemv_gaudi2.h), one node: sum the gate/up projection's K splits,
// SiLU(gate) * up, quantize each route's activations to E4M3 with one scale, and fold the route's router weight into
// that scale (the down GEMV multiplies its output by it, so its splits only need summing).
//
//   h [splits, routes, 2I] FP32 in the GEMV's lane order (gate = first I, up = second I, the same order in both)
//   activation [routes, I] E4M3 in natural order: the GEMV's lane order is sigma (moe_fp8_gemv_gaudi2.h), 64-chunk
//   4 B + q lane i = activation 256 B + 4 i + q, so converting chunk q into byte slot q of each 32-bit lane gives the
//   256 natural bytes of block B
//   scale [routes] = amax / 240 * route_weight[route]
//
// A point owns a route.
static inline float64 lanes_max(float64 value)
{
    // Every lane = the maximum over the 64 lanes, as silu_mul_quant_bf16_gaudi2.c (lane broadcasts, no lookup table).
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

void main(tensor h, tensor route_weight, tensor activation, tensor scale)
{
    const int5 begin = get_index_space_offset();
    const int5 end = begin + get_index_space_size();
    const int inter = get_dim_size(activation, 0);
    const int splits = get_dim_size(h, 2);
    float64 act[16];  // I <= 1024

    for (int route = begin[0]; route < end[0]; ++route) {
        float64 amax = 0;
        for (int c = 0; c < inter / 64; ++c) {
            int5 gc = {64 * c, route, 0, 0, 0};
            int5 uc = {inter + 64 * c, route, 0, 0, 0};
            float64 gate = v_f32_ld_tnsr_b(gc, h);
            float64 up = v_f32_ld_tnsr_b(uc, h);
            for (int s = 1; s < splits; ++s) {
                gc[2] = s;
                uc[2] = s;
                gate += v_f32_ld_tnsr_b(gc, h);
                up += v_f32_ld_tnsr_b(uc, h);
            }
            const float64 a = gate * v_sigmoid_f32(gate) * up;
            act[c] = a;
            amax = v_f32_max_b(amax, v_f32_abs_b(a));
        }
        amax = lanes_max(amax);
        const float64 step = (amax + 1.0e-12f) * (1.0f / 240.0f);
        const float64 inverse = v_reciprocal_f32(step);
        const int5 rc = {route, 0, 0, 0, 0};
        const float weight = s_f32_ld_g(gen_addr(rc, route_weight));
        v_f32_st_tnsr_partial(rc, scale, step * weight, 0, 0);
        for (int block = 0; block < inter / 256; ++block) {
            minifloat256 packed = 0;
            packed = v_convert_f32_to_f8_b(act[4 * block] * inverse, 0, SW_CLIP_FP, packed);
            packed = v_convert_f32_to_f8_b(act[4 * block + 1] * inverse, 1, SW_CLIP_FP, packed);
            packed = v_convert_f32_to_f8_b(act[4 * block + 2] * inverse, 2, SW_CLIP_FP, packed);
            packed = v_convert_f32_to_f8_b(act[4 * block + 3] * inverse, 3, SW_CLIP_FP, packed);
            const int5 ac = {256 * block, route, 0, 0, 0};
            v_f8_st_tnsr(ac, activation, packed);
        }
    }
}
