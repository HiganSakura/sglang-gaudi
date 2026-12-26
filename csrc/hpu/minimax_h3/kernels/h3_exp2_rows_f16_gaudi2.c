// SPDX-License-Identifier: Apache-2.0
// MiniMax-H3 attention probabilities: probs = 2^(scores - row max) in BF16, and their row sums in FP32.
//
// scores [B, H, R, L] FP16 are attention logits in log2 units (the softmax scale times log2(e) is folded into q);
// keys from `live` (I32 [1]) on are padding: excluded from the maximum, probability 0. One index point owns a row:
// pass 1 copies the row's live tiles into vector local memory and takes their maximum, pass 2 exponentiates from
// there, so each score is read from HBM once. A row longer than vector local memory holds (MAX_TILES tiles) keeps
// its first MAX_TILES tiles there and reads the rest from HBM twice, once a pass.
//
// 2^x for x = score - max <= 0 (exact in FP16 near the maximum, where the terms that matter are): n = floor(x),
// f = x - n in [0, 1), 2^f by a minimax quadratic in FP16 (relative error 0.22%), rounded once to BF16, the exponent
// added to the BF16 bits. x is clamped below at -125 so the exponent field never underflows; 2^-125 is negligible
// against the row's largest term, 1.

#define KEY_TILE 128
// The FP16 tiles of a row vector local memory holds (80 KB, some taken by the compiler): 38912 keys. A multiple of
// 2 * GROUP (pass 2's unrolled loop over them).
#define MAX_TILES 304
// Tiles loaded ahead in pass 1: one group's loads are in flight during the other's stores (HBM latency).
#define GROUP 4

static inline bfloat128 exp2_tile(half128 scores, half128 maximum) {
    const half128 low = -125.0;
    const half128 x = v_f16_max_b(scores - maximum, low);
    const short128 n = v_convert_f16_to_i16_b(x, SW_RD);
    const half128 f = x - v_convert_i16_to_f16_b(n, SW_RHNE);
    const half128 p = (f * (half)0.3470 + (half)0.6508) * f + (half)1.0022;
    // p is in [1, 2]: its BF16 exponent field is 127 (128 for 2.0, still 2^x), n adds to it.
    return as_bfloat128(as_short128(v_convert_f16_to_bf16_b(p, SW_RHNE)) + (n << 7));
}

// The maximum over all 128 lanes, in every lane. The lane moves keep the destination's own value where they write
// nothing (income), which is at most the maximum: zeros there would floor a negative maximum at 0.
static inline half128 lane_max(half128 value) {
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
    float128 pair;
    pair.v1 = result;
    pair.v2 = result;
    return v_convert_f32_to_f16_all_b(pair);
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

// Experimental builds only (CMake -DH3_EXPERIMENTAL_KERNELS=ON, GUID minimax_h3_exp2_rows_f16_v<N>): single-pass
// streaming variants that bound what the served kernel (variant 0) could reach. They take no row maximum, so their
// probabilities are not attention's: they exist to be timed.
//   1: copy floor, BF16(score) and its row sum (no maximum, no exponent)
//   2: the served 2^x with the maximum fixed at 0 (the cost of the exponent without the vector local memory pass)
//   4: 2^x as round(x * 128) + 16256 written into the BF16 bits (the cheapest exponent; 1.8% error)
#ifndef H3_VARIANT
#define H3_VARIANT 0
#endif

#if H3_VARIANT != 0
static inline bfloat128 variant_tile(half128 scores) {
#if H3_VARIANT == 1
    return v_convert_f16_to_bf16_b(scores, SW_RHNE);
#elif H3_VARIANT == 2
    const half128 zero = 0.0;
    return exp2_tile(scores, zero);
#elif H3_VARIANT == 4
    const half128 low = -125.0;
    const half128 x = v_f16_max_b(scores, low) * (half)128.0;
    const short128 n = v_convert_f16_to_i16_b(x, SW_RHNE);
    return as_bfloat128(n + (short)16256);
#else
#error "unknown H3_VARIANT"
#endif
}

static void variant_rows(tensor scores, tensor live, tensor probs, tensor sums) {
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
    const bfloat128 ones = 1.0;
    const bfloat128 zeros = 0.0;
    for (int batch = start[2]; batch < end[2]; ++batch) {
        for (int head = start[1]; head < end[1]; ++head) {
            for (int row_index = start[0]; row_index < end[0]; ++row_index) {
                float128 t0, t1, t2, t3;
                t0.v1 = t0.v2 = t1.v1 = t1.v2 = t2.v1 = t2.v2 = t3.v1 = t3.v2 = 0.0f;
                int5 at = {0, row_index, head, batch, 0};
                half128 a0 = v_f16_ld_tnsr_b(at, scores);
                at[0] += KEY_TILE;
                half128 a1 = v_f16_ld_tnsr_b(at, scores);
                at[0] += KEY_TILE;
                half128 a2 = v_f16_ld_tnsr_b(at, scores);
                at[0] += KEY_TILE;
                half128 a3 = v_f16_ld_tnsr_b(at, scores);
                for (int tile = 0; tile < grouped_tiles; tile += GROUP) {
                    // Loads past the last group read later tiles or the tensor's padding and are never used.
                    int5 next = {(tile + GROUP) * KEY_TILE, row_index, head, batch, 0};
                    const half128 b0 = v_f16_ld_tnsr_b(next, scores);
                    next[0] += KEY_TILE;
                    const half128 b1 = v_f16_ld_tnsr_b(next, scores);
                    next[0] += KEY_TILE;
                    const half128 b2 = v_f16_ld_tnsr_b(next, scores);
                    next[0] += KEY_TILE;
                    const half128 b3 = v_f16_ld_tnsr_b(next, scores);
                    int5 out = {tile * KEY_TILE, row_index, head, batch, 0};
                    const bfloat128 e0 = variant_tile(a0);
                    const bfloat128 e1 = variant_tile(a1);
                    const bfloat128 e2 = variant_tile(a2);
                    const bfloat128 e3 = variant_tile(a3);
                    v_bf16_st_tnsr(out, probs, e0);
                    out[0] += KEY_TILE;
                    v_bf16_st_tnsr(out, probs, e1);
                    out[0] += KEY_TILE;
                    v_bf16_st_tnsr(out, probs, e2);
                    out[0] += KEY_TILE;
                    v_bf16_st_tnsr(out, probs, e3);
                    t0 = v_bf16_mac_acc32_b(e0, ones, t0);
                    t1 = v_bf16_mac_acc32_b(e1, ones, t1);
                    t2 = v_bf16_mac_acc32_b(e2, ones, t2);
                    t3 = v_bf16_mac_acc32_b(e3, ones, t3);
                    a0 = b0;
                    a1 = b1;
                    a2 = b2;
                    a3 = b3;
                }
                for (int tile = grouped_tiles; tile < live_tiles; ++tile) {
                    int5 out = {tile * KEY_TILE, row_index, head, batch, 0};
                    bfloat128 value = variant_tile(v_f16_ld_tnsr_b(out, scores));
                    value = v_bf16_sel_less_i16_b(position, (short)(live_keys - tile * KEY_TILE), value, zeros);
                    v_bf16_st_tnsr(out, probs, value);
                    t0 = v_bf16_mac_acc32_b(value, ones, t0);
                }
                for (int tile = live_tiles; tile < tiles; ++tile) {
                    int5 out = {tile * KEY_TILE, row_index, head, batch, 0};
                    v_bf16_st_tnsr(out, probs, zeros);
                }
                const float64 sum = ((t0.v1 + t1.v1) + (t2.v1 + t3.v1)) + ((t0.v2 + t1.v2) + (t2.v2 + t3.v2));
                int5 row_coord = {0, row_index, head, batch, 0};
                v_f32_st_tnsr(row_coord, sums, lane_sum(sum));
            }
        }
    }
}
#endif

// H3_WITH_MAX (GUID minimax_h3_exp2_rows_max_f16): also each row's maximum, F32 [B, H, R, 1], so key blocks
// exponentiated apart can be merged exactly (the tiled attention).
#ifdef H3_WITH_MAX
#define H3_MAX_TENSOR , tensor maxima
#define H3_STORE_MAX(coord, maximum) v_f32_st_tnsr((coord), maxima, v_convert_f16_to_f32_all_b(maximum).v1)
#else
#define H3_MAX_TENSOR
#define H3_STORE_MAX(coord, maximum)
#endif

void main(tensor scores, tensor live, tensor probs, tensor sums H3_MAX_TENSOR) {
#if H3_VARIANT != 0
    variant_rows(scores, live, probs, sums);
    return;
#endif
    const int5 start = get_index_space_offset();
    const int5 end = start + get_index_space_size();
    const int keys = get_dim_size(scores, 0);
    const int tiles = keys / KEY_TILE;
    int5 origin = {0, 0, 0, 0, 0};
    int live_keys = s_i32_ld_g(gen_addr(origin, live));
    live_keys = live_keys < keys ? live_keys : keys;
    live_keys = live_keys > 1 ? live_keys : 1;
    const int full_tiles = live_keys / KEY_TILE;
    // Tiles holding a live key; the last may be partly padding.
    const int live_tiles = (live_keys + KEY_TILE - 1) / KEY_TILE;
    // A multiple of 2 * GROUP: pass 2's group loop is unrolled twice, and the TPC compiler's unrolled loop runs
    // whole unrolled iterations (an odd group count ran one group too many: wrong sums, NaN from unwritten memory).
    const int grouped_tiles = full_tiles - full_tiles % (2 * GROUP);
    const short128 position = as_short128(read_lane_id_2b_b());
    const half128 lowest = -65504.0;
    const bfloat128 ones = 1.0;
    const bfloat128 zeros = 0.0;

    half128 row[MAX_TILES];
    if (live_tiles > MAX_TILES) {
        // Long rows: full_tiles >= MAX_TILES here. Tiles [0, MAX_TILES) as below, then the full tiles past them in
        // groups straight from HBM (max only in pass 1, re-read in pass 2), then the last partly-live ones.
        const int long_grouped = full_tiles - (full_tiles - MAX_TILES) % (2 * GROUP);
        for (int batch = start[2]; batch < end[2]; ++batch) {
            for (int head = start[1]; head < end[1]; ++head) {
                for (int row_index = start[0]; row_index < end[0]; ++row_index) {
                    int5 at = {0, row_index, head, batch, 0};
                    half128 m0 = lowest, m1 = lowest, m2 = lowest, m3 = lowest;
                    half128 a0 = v_f16_ld_tnsr_b(at, scores);
                    at[0] += KEY_TILE;
                    half128 a1 = v_f16_ld_tnsr_b(at, scores);
                    at[0] += KEY_TILE;
                    half128 a2 = v_f16_ld_tnsr_b(at, scores);
                    at[0] += KEY_TILE;
                    half128 a3 = v_f16_ld_tnsr_b(at, scores);
                    for (int tile = 0; tile < MAX_TILES; tile += GROUP) {
                        int5 next = {(tile + GROUP) * KEY_TILE, row_index, head, batch, 0};
                        const half128 b0 = v_f16_ld_tnsr_b(next, scores);
                        next[0] += KEY_TILE;
                        const half128 b1 = v_f16_ld_tnsr_b(next, scores);
                        next[0] += KEY_TILE;
                        const half128 b2 = v_f16_ld_tnsr_b(next, scores);
                        next[0] += KEY_TILE;
                        const half128 b3 = v_f16_ld_tnsr_b(next, scores);
                        row[tile] = a0;
                        row[tile + 1] = a1;
                        row[tile + 2] = a2;
                        row[tile + 3] = a3;
                        m0 = v_f16_max_b(m0, a0);
                        m1 = v_f16_max_b(m1, a1);
                        m2 = v_f16_max_b(m2, a2);
                        m3 = v_f16_max_b(m3, a3);
                        a0 = b0;
                        a1 = b1;
                        a2 = b2;
                        a3 = b3;
                    }
                    // a0..a3 hold tiles MAX_TILES.. now (the last group's loads ahead).
                    for (int tile = MAX_TILES; tile < long_grouped; tile += GROUP) {
                        int5 next = {(tile + GROUP) * KEY_TILE, row_index, head, batch, 0};
                        const half128 b0 = v_f16_ld_tnsr_b(next, scores);
                        next[0] += KEY_TILE;
                        const half128 b1 = v_f16_ld_tnsr_b(next, scores);
                        next[0] += KEY_TILE;
                        const half128 b2 = v_f16_ld_tnsr_b(next, scores);
                        next[0] += KEY_TILE;
                        const half128 b3 = v_f16_ld_tnsr_b(next, scores);
                        m0 = v_f16_max_b(m0, a0);
                        m1 = v_f16_max_b(m1, a1);
                        m2 = v_f16_max_b(m2, a2);
                        m3 = v_f16_max_b(m3, a3);
                        a0 = b0;
                        a1 = b1;
                        a2 = b2;
                        a3 = b3;
                    }
                    for (int tile = long_grouped; tile < live_tiles; ++tile) {
                        int5 tile_at = {tile * KEY_TILE, row_index, head, batch, 0};
                        half128 value = v_f16_ld_tnsr_b(tile_at, scores);
                        value = v_f16_sel_less_i16_b(position, (short)(live_keys - tile * KEY_TILE), value, lowest);
                        m0 = v_f16_max_b(m0, value);
                    }
                    const half128 maximum = lane_max(v_f16_max_b(v_f16_max_b(m0, m1), v_f16_max_b(m2, m3)));

                    float128 t0, t1, t2, t3;
                    t0.v1 = t0.v2 = t1.v1 = t1.v2 = t2.v1 = t2.v2 = t3.v1 = t3.v2 = 0.0f;
                    #pragma loop_unroll(2)
                    for (int tile = 0; tile < MAX_TILES; tile += GROUP) {
                        int5 out = {tile * KEY_TILE, row_index, head, batch, 0};
                        const bfloat128 e0 = exp2_tile(row[tile], maximum);
                        const bfloat128 e1 = exp2_tile(row[tile + 1], maximum);
                        const bfloat128 e2 = exp2_tile(row[tile + 2], maximum);
                        const bfloat128 e3 = exp2_tile(row[tile + 3], maximum);
                        v_bf16_st_tnsr(out, probs, e0);
                        out[0] += KEY_TILE;
                        v_bf16_st_tnsr(out, probs, e1);
                        out[0] += KEY_TILE;
                        v_bf16_st_tnsr(out, probs, e2);
                        out[0] += KEY_TILE;
                        v_bf16_st_tnsr(out, probs, e3);
                        t0 = v_bf16_mac_acc32_b(e0, ones, t0);
                        t1 = v_bf16_mac_acc32_b(e1, ones, t1);
                        t2 = v_bf16_mac_acc32_b(e2, ones, t2);
                        t3 = v_bf16_mac_acc32_b(e3, ones, t3);
                    }
                    int5 again = {MAX_TILES * KEY_TILE, row_index, head, batch, 0};
                    a0 = v_f16_ld_tnsr_b(again, scores);
                    again[0] += KEY_TILE;
                    a1 = v_f16_ld_tnsr_b(again, scores);
                    again[0] += KEY_TILE;
                    a2 = v_f16_ld_tnsr_b(again, scores);
                    again[0] += KEY_TILE;
                    a3 = v_f16_ld_tnsr_b(again, scores);
                    for (int tile = MAX_TILES; tile < long_grouped; tile += GROUP) {
                        int5 next = {(tile + GROUP) * KEY_TILE, row_index, head, batch, 0};
                        const half128 b0 = v_f16_ld_tnsr_b(next, scores);
                        next[0] += KEY_TILE;
                        const half128 b1 = v_f16_ld_tnsr_b(next, scores);
                        next[0] += KEY_TILE;
                        const half128 b2 = v_f16_ld_tnsr_b(next, scores);
                        next[0] += KEY_TILE;
                        const half128 b3 = v_f16_ld_tnsr_b(next, scores);
                        int5 out = {tile * KEY_TILE, row_index, head, batch, 0};
                        const bfloat128 e0 = exp2_tile(a0, maximum);
                        const bfloat128 e1 = exp2_tile(a1, maximum);
                        const bfloat128 e2 = exp2_tile(a2, maximum);
                        const bfloat128 e3 = exp2_tile(a3, maximum);
                        v_bf16_st_tnsr(out, probs, e0);
                        out[0] += KEY_TILE;
                        v_bf16_st_tnsr(out, probs, e1);
                        out[0] += KEY_TILE;
                        v_bf16_st_tnsr(out, probs, e2);
                        out[0] += KEY_TILE;
                        v_bf16_st_tnsr(out, probs, e3);
                        t0 = v_bf16_mac_acc32_b(e0, ones, t0);
                        t1 = v_bf16_mac_acc32_b(e1, ones, t1);
                        t2 = v_bf16_mac_acc32_b(e2, ones, t2);
                        t3 = v_bf16_mac_acc32_b(e3, ones, t3);
                        a0 = b0;
                        a1 = b1;
                        a2 = b2;
                        a3 = b3;
                    }
                    for (int tile = long_grouped; tile < live_tiles; ++tile) {
                        int5 tile_at = {tile * KEY_TILE, row_index, head, batch, 0};
                        bfloat128 value = exp2_tile(v_f16_ld_tnsr_b(tile_at, scores), maximum);
                        value = v_bf16_sel_less_i16_b(position, (short)(live_keys - tile * KEY_TILE), value, zeros);
                        v_bf16_st_tnsr(tile_at, probs, value);
                        t0 = v_bf16_mac_acc32_b(value, ones, t0);
                    }
                    for (int tile = live_tiles; tile < tiles; ++tile) {
                        int5 out = {tile * KEY_TILE, row_index, head, batch, 0};
                        v_bf16_st_tnsr(out, probs, zeros);
                    }
                    const float64 sum = ((t0.v1 + t1.v1) + (t2.v1 + t3.v1)) + ((t0.v2 + t1.v2) + (t2.v2 + t3.v2));
                    int5 row_coord = {0, row_index, head, batch, 0};
                    v_f32_st_tnsr(row_coord, sums, lane_sum(sum));
                    H3_STORE_MAX(row_coord, maximum);
                }
            }
        }
        return;
    }
    for (int batch = start[2]; batch < end[2]; ++batch) {
        for (int head = start[1]; head < end[1]; ++head) {
            for (int row_index = start[0]; row_index < end[0]; ++row_index) {
                int5 at = {0, row_index, head, batch, 0};
                half128 m0 = lowest, m1 = lowest, m2 = lowest, m3 = lowest;
                half128 a0 = v_f16_ld_tnsr_b(at, scores);
                at[0] += KEY_TILE;
                half128 a1 = v_f16_ld_tnsr_b(at, scores);
                at[0] += KEY_TILE;
                half128 a2 = v_f16_ld_tnsr_b(at, scores);
                at[0] += KEY_TILE;
                half128 a3 = v_f16_ld_tnsr_b(at, scores);
                for (int tile = 0; tile < grouped_tiles; tile += GROUP) {
                    // Loads past the last group read later tiles or the tensor's padding and are never used.
                    int5 next = {(tile + GROUP) * KEY_TILE, row_index, head, batch, 0};
                    const half128 b0 = v_f16_ld_tnsr_b(next, scores);
                    next[0] += KEY_TILE;
                    const half128 b1 = v_f16_ld_tnsr_b(next, scores);
                    next[0] += KEY_TILE;
                    const half128 b2 = v_f16_ld_tnsr_b(next, scores);
                    next[0] += KEY_TILE;
                    const half128 b3 = v_f16_ld_tnsr_b(next, scores);
                    row[tile] = a0;
                    row[tile + 1] = a1;
                    row[tile + 2] = a2;
                    row[tile + 3] = a3;
                    m0 = v_f16_max_b(m0, a0);
                    m1 = v_f16_max_b(m1, a1);
                    m2 = v_f16_max_b(m2, a2);
                    m3 = v_f16_max_b(m3, a3);
                    a0 = b0;
                    a1 = b1;
                    a2 = b2;
                    a3 = b3;
                }
                for (int tile = grouped_tiles; tile < live_tiles; ++tile) {
                    int5 tile_at = {tile * KEY_TILE, row_index, head, batch, 0};
                    half128 value = v_f16_ld_tnsr_b(tile_at, scores);
                    value = v_f16_sel_less_i16_b(position, (short)(live_keys - tile * KEY_TILE), value, lowest);
                    row[tile] = value;
                    m0 = v_f16_max_b(m0, value);
                }
                const half128 maximum = lane_max(v_f16_max_b(v_f16_max_b(m0, m1), v_f16_max_b(m2, m3)));

                // Four independent sums: one accumulator's MAC chain stalls on its latency.
                float128 t0, t1, t2, t3;
                t0.v1 = t0.v2 = t1.v1 = t1.v2 = t2.v1 = t2.v2 = t3.v1 = t3.v2 = 0.0f;
                #pragma loop_unroll(2)
                for (int tile = 0; tile < grouped_tiles; tile += GROUP) {
                    int5 out = {tile * KEY_TILE, row_index, head, batch, 0};
                    const bfloat128 e0 = exp2_tile(row[tile], maximum);
                    const bfloat128 e1 = exp2_tile(row[tile + 1], maximum);
                    const bfloat128 e2 = exp2_tile(row[tile + 2], maximum);
                    const bfloat128 e3 = exp2_tile(row[tile + 3], maximum);
                    v_bf16_st_tnsr(out, probs, e0);
                    out[0] += KEY_TILE;
                    v_bf16_st_tnsr(out, probs, e1);
                    out[0] += KEY_TILE;
                    v_bf16_st_tnsr(out, probs, e2);
                    out[0] += KEY_TILE;
                    v_bf16_st_tnsr(out, probs, e3);
                    t0 = v_bf16_mac_acc32_b(e0, ones, t0);
                    t1 = v_bf16_mac_acc32_b(e1, ones, t1);
                    t2 = v_bf16_mac_acc32_b(e2, ones, t2);
                    t3 = v_bf16_mac_acc32_b(e3, ones, t3);
                }
                for (int tile = grouped_tiles; tile < live_tiles; ++tile) {
                    int5 out = {tile * KEY_TILE, row_index, head, batch, 0};
                    // Padding lanes hold the lowest FP16 and come out 2^-125; zero them.
                    bfloat128 value = exp2_tile(row[tile], maximum);
                    value = v_bf16_sel_less_i16_b(position, (short)(live_keys - tile * KEY_TILE), value, zeros);
                    v_bf16_st_tnsr(out, probs, value);
                    t0 = v_bf16_mac_acc32_b(value, ones, t0);
                }
                for (int tile = live_tiles; tile < tiles; ++tile) {
                    int5 out = {tile * KEY_TILE, row_index, head, batch, 0};
                    v_bf16_st_tnsr(out, probs, zeros);
                }
                const float64 sum = ((t0.v1 + t1.v1) + (t2.v1 + t3.v1)) + ((t0.v2 + t1.v2) + (t2.v2 + t3.v2));
                int5 row_coord = {0, row_index, head, batch, 0};
                v_f32_st_tnsr(row_coord, sums, lane_sum(sum));
                H3_STORE_MAX(row_coord, maximum);
            }
        }
    }
}
