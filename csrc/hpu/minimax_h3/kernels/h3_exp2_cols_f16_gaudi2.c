// SPDX-License-Identifier: Apache-2.0
// MiniMax-H3 attention probabilities over a transposed score tile: scores_t [K, Q] FP16 (log2 units) is K x Q^T for
// a block of K keys and Q queries, query innermost, so the 128 lanes of a vector are 128 queries and every reduction
// a query needs (its maximum over the keys, its sum) is lane-wise: no cross-lane step, no per-row setup. The row
// kernel (h3_exp2_rows_f16_gaudi2.c) spends ~600 cycles a row on those, which a short row (a flash tile's key block)
// does not amortize.
//
// probs_t [K, Q] BF16 = 2^(score - query max) for keys before `live` (I32 [1], any value), 0 past it; sums and maxima
// [Q / 128, 2, 64] F32, each 128-query group as its even then its odd queries (the lane order of the F32 halves a
// 128-lane BF16/FP16 vector widens into); the caller interleaves them back. One index point owns 128 queries and
// walks every key twice: the maximum, then the exponentials (the tile sits in SRAM in the flash pipeline).
//
// 2^x as the row kernel: minimax quadratic in FP16, rounded once to BF16, the exponent added to its bits; x clamped
// at -125. Or, built with H3_COLS_LINEAR (GUID minimax_h3_exp2_cols_lin_f16), the BF16 bits round(128 x) + (127 << 7):
// linear in the mantissa, above 2^x by a factor in [1, 1.062] that cancels in the normalization up to that spread
// (measured: H3's video logits within the BF16 noise floor), three vector ops fewer an element.

#define LANES 128
#define UNROLL 4

#ifdef H3_COLS_LINEAR
// (scores - maximum) first: scores reach ~1150 and 128 x overflows FP16 past 511 (to -inf, which converts to -32768);
// x below -127 gives +0.
static inline bfloat128 exp2_tile(half128 scores, half128 maximum) {
    const short128 n = v_convert_f16_to_i16_b((scores - maximum) * (half)128.0, SW_RHNE);
    return as_bfloat128(v_i16_max_b(n + (short)(127 << 7), (short)0));
}
#else
static inline bfloat128 exp2_tile(half128 scores, half128 maximum) {
    const half128 low = -125.0;
    const half128 x = v_f16_max_b(scores - maximum, low);
    const short128 n = v_convert_f16_to_i16_b(x, SW_RD);
    const half128 f = x - v_convert_i16_to_f16_b(n, SW_RHNE);
    const half128 p = (f * (half)0.3470 + (half)0.6508) * f + (half)1.0022;
    return as_bfloat128(as_short128(v_convert_f16_to_bf16_b(p, SW_RHNE)) + (n << 7));
}
#endif

#define LOAD4(set, first)                              \
    do {                                               \
        at[1] = (first);                               \
        set##0 = v_f16_ld_tnsr_b(at, scores_t);        \
        at[1] = (first) + 1;                           \
        set##1 = v_f16_ld_tnsr_b(at, scores_t);        \
        at[1] = (first) + 2;                           \
        set##2 = v_f16_ld_tnsr_b(at, scores_t);        \
        at[1] = (first) + 3;                           \
        set##3 = v_f16_ld_tnsr_b(at, scores_t);        \
    } while (0)

#define EXP4(set, first)                               \
    do {                                               \
        const bfloat128 e0 = exp2_tile(set##0, maximum); \
        const bfloat128 e1 = exp2_tile(set##1, maximum); \
        const bfloat128 e2 = exp2_tile(set##2, maximum); \
        const bfloat128 e3 = exp2_tile(set##3, maximum); \
        at[1] = (first);                               \
        v_bf16_st_tnsr(at, probs_t, e0);               \
        at[1] = (first) + 1;                           \
        v_bf16_st_tnsr(at, probs_t, e1);               \
        at[1] = (first) + 2;                           \
        v_bf16_st_tnsr(at, probs_t, e2);               \
        at[1] = (first) + 3;                           \
        v_bf16_st_tnsr(at, probs_t, e3);               \
        t0 = v_bf16_mac_acc32_b(e0, ones, t0);         \
        t1 = v_bf16_mac_acc32_b(e1, ones, t1);         \
        t2 = v_bf16_mac_acc32_b(e2, ones, t2);         \
        t3 = v_bf16_mac_acc32_b(e3, ones, t3);         \
    } while (0)

void main(tensor scores_t, tensor live, tensor probs_t, tensor sums, tensor maxima) {
    const int5 start = get_index_space_offset();
    const int5 end = start + get_index_space_size();
    const int keys = get_dim_size(scores_t, 1);
    int5 origin = {0, 0, 0, 0, 0};
    int live_keys = s_i32_ld_g(gen_addr(origin, live));
    live_keys = live_keys < keys ? live_keys : keys;
    // A block wholly past the live keys (flash padding) gives probabilities 0, sum 0 and maximum -65504, which
    // the merge weighs 0.
    live_keys = live_keys > 0 ? live_keys : 0;
    const int grouped = live_keys - live_keys % (2 * UNROLL);
    const half128 lowest = -65504.0;
    const bfloat128 ones = 1.0;
    const bfloat128 zeros = 0.0;
    for (int group = start[0]; group < end[0]; ++group) {
        const int column = group * LANES;
        // Pass 1: each lane's maximum over the live keys, four independent chains; two register sets ping-pong so a
        // set's loads are in flight while the other is reduced (no register moves; loads past the live keys unused).
        half128 m0 = lowest, m1 = lowest, m2 = lowest, m3 = lowest;
        int5 at = {column, 0, 0, 0, 0};
        half128 a0, a1, a2, a3, b0, b1, b2, b3;
        LOAD4(a, 0);
        for (int key = 0; key < grouped; key += 2 * UNROLL) {
            LOAD4(b, key + 4);
            m0 = v_f16_max_b(m0, a0);
            m1 = v_f16_max_b(m1, a1);
            m2 = v_f16_max_b(m2, a2);
            m3 = v_f16_max_b(m3, a3);
            LOAD4(a, key + 8);
            m0 = v_f16_max_b(m0, b0);
            m1 = v_f16_max_b(m1, b1);
            m2 = v_f16_max_b(m2, b2);
            m3 = v_f16_max_b(m3, b3);
        }
        for (int key = grouped; key < live_keys; ++key) {
            at[1] = key;
            m0 = v_f16_max_b(m0, v_f16_ld_tnsr_b(at, scores_t));
        }
        const half128 maximum = v_f16_max_b(v_f16_max_b(m0, m1), v_f16_max_b(m2, m3));

        // Pass 2: the probabilities and their sums, four independent accumulators, the same ping-pong.
        float128 t0, t1, t2, t3;
        t0.v1 = t0.v2 = t1.v1 = t1.v2 = t2.v1 = t2.v2 = t3.v1 = t3.v2 = 0.0f;
        LOAD4(a, 0);
        for (int key = 0; key < grouped; key += 2 * UNROLL) {
            LOAD4(b, key + 4);
            EXP4(a, key);
            LOAD4(a, key + 8);
            EXP4(b, key + 4);
        }
        for (int key = grouped; key < live_keys; ++key) {
            at[1] = key;
            const bfloat128 e = exp2_tile(v_f16_ld_tnsr_b(at, scores_t), maximum);
            v_bf16_st_tnsr(at, probs_t, e);
            t0 = v_bf16_mac_acc32_b(e, ones, t0);
        }
        // Padding keys get probability 0 (the P v product reads them).
        for (int key = live_keys; key < keys; ++key) {
            at[1] = key;
            v_bf16_st_tnsr(at, probs_t, zeros);
        }
        int5 even = {0, 0, group, 0, 0};
        int5 odd = {0, 1, group, 0, 0};
        float128 total;
        total.v1 = (t0.v1 + t1.v1) + (t2.v1 + t3.v1);
        total.v2 = (t0.v2 + t1.v2) + (t2.v2 + t3.v2);
        v_f32_st_tnsr(even, sums, total.v1);
        v_f32_st_tnsr(odd, sums, total.v2);
        const float128 wide = v_convert_f16_to_f32_all_b(maximum);
        v_f32_st_tnsr(even, maxima, wide.v1);
        v_f32_st_tnsr(odd, maxima, wide.v2);
    }
}
