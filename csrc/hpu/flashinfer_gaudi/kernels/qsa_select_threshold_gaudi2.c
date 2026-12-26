// SPDX-License-Identifier: Apache-2.0
// QSA decode block selection, pass 1: a row's threshold. scores [B, W] F32 (only the first lengths[r] are read),
// lengths [B] I32 -> meta [B, 8 (ceil(W / 64) + 1)] I32: [0] the ordered 32-bit key of the block_topk-th largest score,
// [1] how many keys are greater; for 64-block chunk c at 8 (c + 1): the bit masks of its blocks above / at the
// threshold (low and high 32 blocks each), then the keys above / at it before the chunk.
// A row with lengths[r] <= block_topk keeps every block and is skipped. Index space [B].
// Scores must be >= 0 (the indexer's sums of relu), so their F32 bits order as unsigned integers and the threshold is
// exact: a bisection over bits 30..0, each pass bounded by the row's length, not the table width.
static inline uint64 ordered(float64 values) { return as_uint64(values); }

static inline int64 sum_broadcast(int64 value) {
    value = v_i32_reduce_add(value);
    return v_i32_shuffle_b(value, (uchar256)0x80, 0, value);
}

#ifdef QSA_KNOWN_THRESHOLD
// qsa_select_mask_gaudi2.c: the threshold is given (known [B, *] I32, its [0] the ordered key a pass 1 over a superset
// holding the row's top block_topk found), so only the masks and counts are made: one pass over the row, not 32.
void main(tensor scores, tensor lengths, tensor known, tensor meta, int block_topk) {
#else
void main(tensor scores, tensor lengths, tensor meta, int block_topk) {
#endif
    const int5 begin = get_index_space_offset();
    const int5 end = begin + get_index_space_size();
    const int64 lanes = (int64)V_LANE_ID_32;
    for (int request = begin[0]; request < end[0]; ++request) {
        const int length = s_i32_ld_g(gen_addr((int5){request, 0, 0, 0, 0}, lengths));
        if (length <= block_topk) continue;
        uint64 threshold = 0;
#ifdef QSA_KNOWN_THRESHOLD
        threshold = (uint64)s_u32_ld_g(gen_addr((int5){0, request, 0, 0, 0}, known));
#else
        const int full = length & ~255;
        for (int bit = 30; bit >= 0; --bit) {
            const uint64 trial = threshold | (uint64)(1u << bit);
            int64 t0 = 0, t1 = 0, t2 = 0, t3 = 0;
            for (int offset = 0; offset < full; offset += 256) {
                const uint64 s0 = ordered(v_f32_ld_tnsr_b((int5){offset, request, 0, 0, 0}, scores));
                const uint64 s1 = ordered(v_f32_ld_tnsr_b((int5){offset + 64, request, 0, 0, 0}, scores));
                const uint64 s2 = ordered(v_f32_ld_tnsr_b((int5){offset + 128, request, 0, 0, 0}, scores));
                const uint64 s3 = ordered(v_f32_ld_tnsr_b((int5){offset + 192, request, 0, 0, 0}, scores));
                t0 = v_i32_add_vb(t0, 1, 0, t0, v_u32_cmp_geq_b(s0, trial), 0);
                t1 = v_i32_add_vb(t1, 1, 0, t1, v_u32_cmp_geq_b(s1, trial), 0);
                t2 = v_i32_add_vb(t2, 1, 0, t2, v_u32_cmp_geq_b(s2, trial), 0);
                t3 = v_i32_add_vb(t3, 1, 0, t3, v_u32_cmp_geq_b(s3, trial), 0);
            }
            for (int offset = full; offset < length; offset += 64) {
                const uint64 key = ordered(v_f32_ld_tnsr_b((int5){offset, request, 0, 0, 0}, scores));
                t0 = v_i32_add_vb(t0, 1, 0, t0,
                                  v_i32_cmp_less_b(lanes + offset, length) & v_u32_cmp_geq_b(key, trial), 0);
            }
            const int64 total = sum_broadcast((t0 + t1) + (t2 + t3));
            threshold = v_u32_sel_geq_i32_b(total, block_topk, trial, threshold);
        }
#endif
        // Each 64-block chunk's kept lanes as bit masks (greater, equal: two 32-bit halves each) and the counts before
        // it, so emit workers touch only kept blocks, each at its own place in the output.
        int64 greater = 0, equal = 0;
        const bool64 low = v_i32_cmp_less_b(lanes, 32);
        const bool64 high = v_i32_cmp_geq_b(lanes, 32);
        const int64 bit = v_i32_shl_b((int64)1, lanes & 31);
        for (int offset = 0; offset < length; offset += 64) {
            const int column = 8 * (offset / 64 + 1);
            const float64 score = v_f32_ld_tnsr_b((int5){offset, request, 0, 0, 0}, scores);
            const bool64 valid = v_i32_cmp_less_b(lanes + offset, length);
            const uint64 key = ordered(score);
            const bool64 above = valid & v_u32_cmp_grt_b(key, threshold);
            const bool64 at = valid & v_u32_cmp_eq_b(key, threshold);
            const int64 above_low = sum_broadcast(v_i32_mov_vb(bit, 0, (int64)0, above & low, 0));
            const int64 above_high = sum_broadcast(v_i32_mov_vb(bit, 0, (int64)0, above & high, 0));
            const int64 at_low = sum_broadcast(v_i32_mov_vb(bit, 0, (int64)0, at & low, 0));
            const int64 at_high = sum_broadcast(v_i32_mov_vb(bit, 0, (int64)0, at & high, 0));
            v_i32_st_tnsr_partial((int5){column, request, 0, 0, 0}, meta, above_low, 0, 0);
            v_i32_st_tnsr_partial((int5){column + 1, request, 0, 0, 0}, meta, above_high, 0, 0);
            v_i32_st_tnsr_partial((int5){column + 2, request, 0, 0, 0}, meta, at_low, 0, 0);
            v_i32_st_tnsr_partial((int5){column + 3, request, 0, 0, 0}, meta, at_high, 0, 0);
            v_i32_st_tnsr_partial((int5){column + 4, request, 0, 0, 0}, meta, greater, 0, 0);
            v_i32_st_tnsr_partial((int5){column + 5, request, 0, 0, 0}, meta, equal, 0, 0);
            greater += sum_broadcast(v_i32_mov_vb((int64)1, 0, (int64)0, above, 0));
            equal += sum_broadcast(v_i32_mov_vb((int64)1, 0, (int64)0, at, 0));
        }
        v_u32_st_tnsr_partial((int5){0, request, 0, 0, 0}, meta, threshold, 0, 0);
        v_i32_st_tnsr_partial((int5){1, request, 0, 0, 0}, meta, greater, 0, 0);
    }
}
