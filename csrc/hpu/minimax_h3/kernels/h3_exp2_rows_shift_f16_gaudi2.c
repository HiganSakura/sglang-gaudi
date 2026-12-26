// SPDX-License-Identifier: Apache-2.0
// MiniMax-H3 attention probabilities in one pass against a given per-row shift: probs = 2^(scores - shift) in BF16,
// their row sums F32, and the row's largest live score F32 (the next forward's shift).
//
// scores [B, H, R, L] FP16 in log2 units, shift [B, H, R, 1] F32: softmax is unchanged by the shift, and FP16 keeps
// x = score - shift exact near 0 while |row max - shift| stays small (the caller checks the returned maxima against
// the shift it gave and fails when they drift apart). Keys from `live` (I32 [1]) on are padding: probability 0, not in
// the maximum. The served two-pass kernel (h3_exp2_rows_f16_gaudi2.c) spends its first pass finding the maximum; here
// each score is read once and exponentiated straight away, four tiles loaded ahead.
//
// 2^x as the row kernel (minimax quadratic in FP16, exponent added to the BF16 bits), x clamped below at -125. A shift
// far below the row maximum (x past 127) corrupts that row's probabilities; the maxima returned show it, and the caller
// fails the request on such drift.

#define KEY_TILE 128
#ifndef GROUP
#define GROUP 4
#endif

static inline bfloat128 exp2_tile(half128 scores, half128 shift) {
    const half128 low = -125.0;
    const half128 x = v_f16_max_b(scores - shift, low);
    const short128 n = v_convert_f16_to_i16_b(x, SW_RD);
    const half128 f = x - v_convert_i16_to_f16_b(n, SW_RHNE);
    const half128 p = (f * (half)0.3470 + (half)0.6508) * f + (half)1.0022;
    return as_bfloat128(as_short128(v_convert_f16_to_bf16_b(p, SW_RHNE)) + (n << 7));
}

// The maximum over all 128 lanes, in every lane (see h3_exp2_rows_f16_gaudi2.c lane_max), F32.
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

static inline float64 lane_sum(float64 sum) {
    sum += v_f32_mov_dual_group_all_b(sum, 0xffffffff, 1, 0, 3, 2, MkWrA(3, 3, 3, 3), 0);
    sum += v_f32_mov_dual_group_all_b(sum, 0xffffffff, 2, 3, 0, 1, MkWrA(3, 3, 3, 3), 0);
    sum += v_f32_mov_group_b(sum, 0xffffffff, 63, 0);
    const float64 a = v_f32_shuffle_b(sum, (uchar256)0x80, 0, sum) + v_f32_shuffle_b(sum, (uchar256)0x81, 0, sum);
    const float64 b = v_f32_shuffle_b(sum, (uchar256)0x82, 0, sum) + v_f32_shuffle_b(sum, (uchar256)0x83, 0, sum);
    const float64 c = v_f32_shuffle_b(sum, (uchar256)0x84, 0, sum) + v_f32_shuffle_b(sum, (uchar256)0x85, 0, sum);
    const float64 d = v_f32_shuffle_b(sum, (uchar256)0x86, 0, sum) + v_f32_shuffle_b(sum, (uchar256)0x87, 0, sum);
    return (a + b) + (c + d);
}

void main(tensor scores, tensor live, tensor shift, tensor probs, tensor sums, tensor maxima) {
    const int5 start = get_index_space_offset();
    const int5 end = start + get_index_space_size();
    const int keys = get_dim_size(scores, 0);
    const int tiles = keys / KEY_TILE;
    int5 origin = {0, 0, 0, 0, 0};
    int live_keys = s_i32_ld_g(gen_addr(origin, live));
    live_keys = live_keys < keys ? live_keys : keys;
    live_keys = live_keys > 1 ? live_keys : 1;
    const int full_tiles = live_keys / KEY_TILE;
    const int live_tiles = (live_keys + KEY_TILE - 1) / KEY_TILE;
    const int grouped_tiles = full_tiles - full_tiles % GROUP;
    const short128 position = as_short128(read_lane_id_2b_b());
    const half128 lowest = -65504.0;
    const bfloat128 ones = 1.0;
    const bfloat128 zeros = 0.0;
    for (int batch = start[2]; batch < end[2]; ++batch) {
        for (int head = start[1]; head < end[1]; ++head) {
            for (int row_index = start[0]; row_index < end[0]; ++row_index) {
                int5 row_coord = {0, row_index, head, batch, 0};
                const half128 shift_v = (half)s_f32_ld_g(gen_addr(row_coord, shift));
                float128 t0, t1, t2, t3;
                t0.v1 = t0.v2 = t1.v1 = t1.v2 = t2.v1 = t2.v2 = t3.v1 = t3.v2 = 0.0f;
                half128 m0 = lowest, m1 = lowest, m2 = lowest, m3 = lowest;
                int5 at = {0, row_index, head, batch, 0};
                half128 a[GROUP];
                #pragma loop_unroll(GROUP)
                for (int i = 0; i < GROUP; ++i) {
                    a[i] = v_f16_ld_tnsr_b(at, scores);
                    at[0] += KEY_TILE;
                }
                for (int tile = 0; tile < grouped_tiles; tile += GROUP) {
                    // Loads past the last group read later tiles or the tensor's padding and are never used.
                    int5 next = {(tile + GROUP) * KEY_TILE, row_index, head, batch, 0};
                    half128 b[GROUP];
                    #pragma loop_unroll(GROUP)
                    for (int i = 0; i < GROUP; ++i) {
                        b[i] = v_f16_ld_tnsr_b(next, scores);
                        next[0] += KEY_TILE;
                    }
                    int5 out = {tile * KEY_TILE, row_index, head, batch, 0};
                    // Four maxima and four sums, tile i into slot i % 4: one accumulator's chain stalls on its latency.
                    #pragma loop_unroll(GROUP)
                    for (int i = 0; i < GROUP; ++i) {
                        const bfloat128 e = exp2_tile(a[i], shift_v);
                        v_bf16_st_tnsr(out, probs, e);
                        out[0] += KEY_TILE;
                        if (i % 4 == 0) {
                            m0 = v_f16_max_b(m0, a[i]);
                            t0 = v_bf16_mac_acc32_b(e, ones, t0);
                        } else if (i % 4 == 1) {
                            m1 = v_f16_max_b(m1, a[i]);
                            t1 = v_bf16_mac_acc32_b(e, ones, t1);
                        } else if (i % 4 == 2) {
                            m2 = v_f16_max_b(m2, a[i]);
                            t2 = v_bf16_mac_acc32_b(e, ones, t2);
                        } else {
                            m3 = v_f16_max_b(m3, a[i]);
                            t3 = v_bf16_mac_acc32_b(e, ones, t3);
                        }
                    }
                    #pragma loop_unroll(GROUP)
                    for (int i = 0; i < GROUP; ++i) {
                        a[i] = b[i];
                    }
                }
                for (int tile = grouped_tiles; tile < live_tiles; ++tile) {
                    int5 out = {tile * KEY_TILE, row_index, head, batch, 0};
                    const short remaining = (short)(live_keys - tile * KEY_TILE);
                    const half128 value = v_f16_sel_less_i16_b(position, remaining, v_f16_ld_tnsr_b(out, scores), lowest);
                    m0 = v_f16_max_b(m0, value);
                    bfloat128 e = exp2_tile(value, shift_v);
                    e = v_bf16_sel_less_i16_b(position, remaining, e, zeros);
                    v_bf16_st_tnsr(out, probs, e);
                    t0 = v_bf16_mac_acc32_b(e, ones, t0);
                }
                for (int tile = live_tiles; tile < tiles; ++tile) {
                    int5 out = {tile * KEY_TILE, row_index, head, batch, 0};
                    v_bf16_st_tnsr(out, probs, zeros);
                }
                const float64 sum = ((t0.v1 + t1.v1) + (t2.v1 + t3.v1)) + ((t0.v2 + t1.v2) + (t2.v2 + t3.v2));
                v_f32_st_tnsr(row_coord, sums, lane_sum(sum));
                v_f32_st_tnsr(row_coord, maxima, lane_max(v_f16_max_b(v_f16_max_b(m0, m1), v_f16_max_b(m2, m3))));
            }
        }
    }
}
