// SPDX-License-Identifier: Apache-2.0
// MoE router for decode-sized batches: per token, the top K of E router logits and a softmax over the kept ones
// (weights = exp(l - max) / sum over the K kept), what fused_topk_torch_native computes for a renormalized softmax
// router (topk of the logits, then a K-wide softmax). Ties go to the lower expert id.
// Tensors (PyTorch order): logits [T, E] BF16 (E % 128 == 0, E <= 512); outputs weights [T, K] F32, ids [T, K] I32
// (K <= 64). Index space [T]: a point owns a token, its logits in VLM (E / 64 FP32 vectors, element order).

#define MAX_VECTORS 8
#define MASKED (-3.0e38f)

// The native all-lanes BF16->FP32 conversion keeps Gaudi's dual-group order; gdn_packed_decode_f32_gaudi2.c's
// repack gives FP32 lanes [0:64] and [64:128] in element order (expert ids are lane positions).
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

// Every lane = the maximum over the 64 lanes (moe_fp8_act_gaudi2.c's lane broadcasts).
static inline float64 lanes_max(float64 value) {
    value = v_f32_max_b(value, v_f32_mov_dual_group_all_b(value, 0xffffffff, 1, 0, 3, 2, MkWrA(3, 3, 3, 3), 0));
    value = v_f32_max_b(value, v_f32_mov_dual_group_all_b(value, 0xffffffff, 2, 3, 0, 1, MkWrA(3, 3, 3, 3), 0));
    value = v_f32_max_b(value, v_f32_mov_group_b(value, 0xffffffff, 63, 0));
    float64 result = v_f32_shuffle_b(value, (uchar256)0x80, 0, value);
#pragma loop_unroll(7)
    for (int lane = 1; lane < 8; ++lane) {
        const uchar256 broadcast = 0x80 | lane;
        result = v_f32_max_b(result, v_f32_shuffle_b(value, broadcast, 0, value));
    }
    return result;
}

// Every lane = the sum over the 64 lanes (norm_math_gaudi2.h row_sum).
static inline float64 lanes_sum(float64 value) {
    value += v_f32_mov_dual_group_all_b(value, 0xffffffff, 1, 0, 3, 2, MkWrA(3, 3, 3, 3), 0);
    value += v_f32_mov_dual_group_all_b(value, 0xffffffff, 2, 3, 0, 1, MkWrA(3, 3, 3, 3), 0);
    value += v_f32_mov_group_b(value, 0xffffffff, 63, 0);
    const float64 a = v_f32_shuffle_b(value, (uchar256)0x80, 0, value) + v_f32_shuffle_b(value, (uchar256)0x81, 0, value);
    const float64 b = v_f32_shuffle_b(value, (uchar256)0x82, 0, value) + v_f32_shuffle_b(value, (uchar256)0x83, 0, value);
    const float64 c = v_f32_shuffle_b(value, (uchar256)0x84, 0, value) + v_f32_shuffle_b(value, (uchar256)0x85, 0, value);
    const float64 d = v_f32_shuffle_b(value, (uchar256)0x86, 0, value) + v_f32_shuffle_b(value, (uchar256)0x87, 0, value);
    return (a + b) + (c + d);
}

void main(tensor logits, tensor weights, tensor ids, int top_k) {
    const int5 start = get_index_space_offset();
    const int5 end = start + get_index_space_size();
    const int vectors = get_dim_size(logits, 0) / 64;
    const float64 lane = v_convert_i32_to_f32_b(as_int64(read_lane_id_4b_b()), 0);
    for (int token = start[0]; token < end[0]; ++token) {
        float64 v[MAX_VECTORS];
#pragma loop_unroll(4)
        for (int c = 0; c < MAX_VECTORS / 2; ++c) {
            const int5 coord = {128 * c, token, 0, 0, 0};
            const float64_pair_t pair = bf16_to_f32_linear(v_bf16_ld_tnsr_b(coord, logits));
            v[2 * c] = 2 * c < vectors ? pair.v1 : MASKED;
            v[2 * c + 1] = 2 * c + 1 < vectors ? pair.v2 : MASKED;
        }
        float64 kept = MASKED;
        float64 kept_id = 0.0f;
        float64 top = 0.0f;
        for (int k = 0; k < top_k; ++k) {
            float64 m = v[0];
#pragma loop_unroll(7)
            for (int j = 1; j < MAX_VECTORS; ++j) m = v_f32_max_b(m, v[j]);
            m = lanes_max(m);
            // The lowest id holding the maximum: max of -id over the lanes that hold it.
            float64 candidate = MASKED;
#pragma loop_unroll(8)
            for (int j = 0; j < MAX_VECTORS; ++j) {
                candidate = v_f32_max_b(candidate, v_f32_sel_eq_f32_b(v[j], m, -(lane + 64.0f * j), MASKED));
            }
            const float64 best = -lanes_max(candidate);
#pragma loop_unroll(8)
            for (int j = 0; j < MAX_VECTORS; ++j) v[j] = v_f32_sel_eq_f32_b(lane + 64.0f * j, best, MASKED, v[j]);
            const float64 slot = (float)k;
            kept = v_f32_sel_eq_f32_b(lane, slot, m, kept);
            kept_id = v_f32_sel_eq_f32_b(lane, slot, best, kept_id);
            if (k == 0) top = m;
        }
        const float64 shares = v_f32_sel_less_f32_b(lane, (float)top_k, v_exp_f32(kept - top), 0.0f);
        const float64 total = lanes_sum(shares);
        const int5 out = {0, token, 0, 0, 0};
        v_f32_st_tnsr(out, weights, shares * v_reciprocal_f32(total));
        v_i32_st_tnsr(out, ids, v_convert_f32_to_i32_b(kept_id, 0));
    }
}
