// SPDX-License-Identifier: Apache-2.0
// MiniMax-H3 attention probabilities against a known per-row shift: probs = 2^(scores - shift) in BF16, elementwise
// along the keys, and each key group's largest live score (the next shift).
//
// scores [B, H, R, L] FP16 are attention logits in log2 units; shift [B, H, R, 1] F32 is any value near the row's
// maximum (softmax is unchanged by it; FP16 keeps x = score - shift exact near 0 while |shift - max| stays small).
// Keys from `live` (I32 [1]) on are padding: probability 0, not in the maximum. One index point owns GROUP_TILES
// 128-key tiles of one row, so the graph compiler can slice the keys (a row needs no other point), which the row
// kernel (h3_exp2_rows_f16_gaudi2.c) cannot offer. Row sums are not computed here: the P.V MME sums the same BF16
// probabilities through a ones column of v.
//
// 2^x as the row kernel: n = floor(x), 2^f by a minimax quadratic in FP16, rounded once to BF16, n added to the
// exponent field; x clamped at -125.

#define KEY_TILE 128
// 640 keys: every H3 row bucket is a multiple of 640.
#define GROUP_TILES 5

static inline bfloat128 exp2_tile(half128 scores, half128 shift) {
    const half128 low = -125.0;
    const half128 x = v_f16_max_b(scores - shift, low);
    const short128 n = v_convert_f16_to_i16_b(x, SW_RD);
    const half128 f = x - v_convert_i16_to_f16_b(n, SW_RHNE);
    const half128 p = (f * (half)0.3470 + (half)0.6508) * f + (half)1.0022;
    return as_bfloat128(as_short128(v_convert_f16_to_bf16_b(p, SW_RHNE)) + (n << 7));
}

// The maximum over all 128 lanes, in every lane, F32 (see h3_exp2_rows_f16_gaudi2.c lane_max).
static inline float64 lane_max(half128 value) {
    const float128 wide = v_convert_f16_to_f32_all_b(value);
    float64 m = v_f32_max_b(wide.v1, wide.v2);
    m = v_f32_max_b(m, v_f32_mov_dual_group_all_b(m, 0xffffffff, 1, 0, 3, 2, MkWrA(3, 3, 3, 3), m));
    m = v_f32_max_b(m, v_f32_mov_dual_group_all_b(m, 0xffffffff, 2, 3, 0, 1, MkWrA(3, 3, 3, 3), m));
    m = v_f32_max_b(m, v_f32_mov_group_b(m, 0xffffffff, 63, m));
    float64 result = m;
    #pragma loop_unroll(8)
    for (int lane = 0; lane < 8; ++lane) {
        const uchar256 broadcast = 0x80 | lane;
        result = v_f32_max_b(result, v_f32_shuffle_b(m, broadcast, 0, m));
    }
    return result;
}

void main(tensor scores, tensor shift, tensor live, tensor probs, tensor group_max) {
    const int5 start = get_index_space_offset();
    const int5 end = start + get_index_space_size();
    int5 origin = {0, 0, 0, 0, 0};
    const int keys = get_dim_size(scores, 0);
    int live_keys = s_i32_ld_g(gen_addr(origin, live));
    live_keys = live_keys < keys ? live_keys : keys;
    live_keys = live_keys > 1 ? live_keys : 1;
    const short128 position = as_short128(read_lane_id_2b_b());
    const half128 lowest = -65504.0;
    const bfloat128 zeros = 0.0;
    for (int batch = start[3]; batch < end[3]; ++batch) {
        for (int head = start[2]; head < end[2]; ++head) {
            for (int row_index = start[1]; row_index < end[1]; ++row_index) {
                int5 row_at = {0, row_index, head, batch, 0};
                const half row_shift = (half)s_f32_ld_g(gen_addr(row_at, shift));
                const half128 shift_v = row_shift;
#ifdef H3_SHIFT_NO_MAX
                // Timing: no group maximum; the padding select only where a tile can hold padding.
                for (int group = start[0]; group < end[0]; ++group) {
                    const int first = group * GROUP_TILES * KEY_TILE;
                    int5 at = {first, row_index, head, batch, 0};
                    half128 s[GROUP_TILES];
                    #pragma loop_unroll(5)
                    for (int t = 0; t < GROUP_TILES; ++t) {
                        s[t] = v_f16_ld_tnsr_b(at, scores);
                        at[0] += KEY_TILE;
                    }
                    at[0] = first;
                    const bool tail = first + GROUP_TILES * KEY_TILE > live_keys;
                    #pragma loop_unroll(5)
                    for (int t = 0; t < GROUP_TILES; ++t) {
#ifdef H3_SHIFT_COPY
                        bfloat128 e = v_convert_f16_to_bf16_b(s[t], SW_RHNE);
#else
                        bfloat128 e = exp2_tile(s[t], shift_v);
#endif
                        if (tail) {
                            int live_lanes = live_keys - (first + t * KEY_TILE);
                            live_lanes = live_lanes < 0 ? 0 : (live_lanes > KEY_TILE ? KEY_TILE : live_lanes);
                            e = v_bf16_sel_less_i16_b(position, (short)live_lanes, e, zeros);
                        }
                        v_bf16_st_tnsr(at, probs, e);
                        at[0] += KEY_TILE;
                    }
                }
                continue;
#endif
                for (int group = start[0]; group < end[0]; ++group) {
                    const int first = group * GROUP_TILES * KEY_TILE;
                    int5 at = {first, row_index, head, batch, 0};
                    half128 s[GROUP_TILES];
                    #pragma loop_unroll(5)
                    for (int t = 0; t < GROUP_TILES; ++t) {
                        s[t] = v_f16_ld_tnsr_b(at, scores);
                        at[0] += KEY_TILE;
                    }
                    half128 m = lowest;
                    at[0] = first;
                    #pragma loop_unroll(5)
                    for (int t = 0; t < GROUP_TILES; ++t) {
                        // Live lanes in this tile, clamped to [0, 128] before it narrows to a short.
                        int live_lanes = live_keys - (first + t * KEY_TILE);
                        live_lanes = live_lanes < 0 ? 0 : (live_lanes > KEY_TILE ? KEY_TILE : live_lanes);
                        const short remaining = (short)live_lanes;
                        // Padding lanes: the lowest FP16 (out of the maximum), probability 0.
                        const half128 value = v_f16_sel_less_i16_b(position, remaining, s[t], lowest);
                        m = v_f16_max_b(m, value);
                        bfloat128 e = exp2_tile(value, shift_v);
                        e = v_bf16_sel_less_i16_b(position, remaining, e, zeros);
                        v_bf16_st_tnsr(at, probs, e);
                        at[0] += KEY_TILE;
                    }
                    int5 out = {group, row_index, head, batch, 0};
                    v_f32_st_tnsr_partial(out, group_max, lane_max(m), 0, 0);
                }
            }
        }
    }
}
