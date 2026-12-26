// SPDX-License-Identifier: Apache-2.0
// QSA decode block selection, pass 2: the selected tokens' cache rows. scores [B, W] F32, lengths [B] I32 (complete
// groups), positions [B] I32 (each row's last position), seq_lengths [B] I32, meta (pass 1),
// token_slots [B, T] I32 (cache row of each position; [1, T]: one table every row reads, a prefill's rows of one
// request) -> out [B, 4K + 3] I32: the cache rows of the kept blocks'
// 4 tokens at columns 4j .. 4j + 3 (j = the block's rank in index order among the kept), of the open group's tokens
// at 4K .. 4K + 2, -1 for none and for tokens at or past seq_lengths[r]. A row with
// lengths[r] <= K keeps blocks 0 .. lengths[r] - 1. Kept = keys above the threshold, then the first keys equal to it
// in index order up to K. Index space [24 workers, B]; a worker takes every 24th 64-block chunk and touches only its
// kept blocks (pass 1's bit masks).
#define WORKERS 24

void main(tensor scores, tensor lengths, tensor positions, tensor seq_lengths, tensor meta, tensor token_slots,
          tensor out, int block_topk) {
    const int5 begin = get_index_space_offset();
    const int5 end = begin + get_index_space_size();
    const int64 lanes = (int64)V_LANE_ID_32;
    const int token_topk = block_topk * 4;
    const bool shared_table = get_dim_size(token_slots, 1) == 1;
    for (int request = begin[1]; request < end[1]; ++request) {
        const int table_row = shared_table ? 0 : request;
        const int length = s_i32_ld_g(gen_addr((int5){request, 0, 0, 0, 0}, lengths));
        const int seq = s_i32_ld_g(gen_addr((int5){request, 0, 0, 0, 0}, seq_lengths));
        const int visible = s_i32_ld_g(gen_addr((int5){request, 0, 0, 0, 0}, positions)) + 1;
        for (int worker = begin[0]; worker < end[0]; ++worker) {
            if (worker == 0) {
                const int tail_start = visible & ~3;
                const int64 tail = lanes + tail_start;
                const bool64 valid = v_i32_cmp_less_b(lanes, 3) & v_i32_cmp_less_b(lanes, visible - tail_start) &
                                     v_i32_cmp_less_b(tail, seq);
                const int64 slots = v_i32_ld_tnsr_b((int5){tail_start, table_row, 0, 0, 0}, token_slots);
                v_i32_st_tnsr_partial((int5){token_topk, request, 0, 0, 0}, out,
                                      v_i32_mov_vb(slots, 0, (int64)-1, valid, 0), 2, 0);
            }
            if (length <= block_topk) {
                const int direct = length * 4 < seq ? length * 4 : seq;
                for (int column = worker * 64; column < token_topk; column += WORKERS * 64) {
                    const int64 token = lanes + column;
                    const int64 slots = v_i32_ld_tnsr_b((int5){column, table_row, 0, 0, 0}, token_slots);
                    v_i32_st_tnsr((int5){column, request, 0, 0, 0}, out,
                                  v_i32_mov_vb(slots, 0, (int64)-1, v_i32_cmp_less_b(token, direct), 0));
                }
                continue;
            }
            const int total_greater = s_i32_ld_g(gen_addr((int5){1, request, 0, 0, 0}, meta));
            const int equal_budget = block_topk - total_greater;
            for (int chunk = worker; chunk * 64 < length; chunk += WORKERS) {
                const int column = 8 * (chunk + 1);
                const unsigned above_low = s_u32_ld_g(gen_addr((int5){column, request, 0, 0, 0}, meta));
                const unsigned above_high = s_u32_ld_g(gen_addr((int5){column + 1, request, 0, 0, 0}, meta));
                const unsigned at_low = s_u32_ld_g(gen_addr((int5){column + 2, request, 0, 0, 0}, meta));
                const unsigned at_high = s_u32_ld_g(gen_addr((int5){column + 3, request, 0, 0, 0}, meta));
                const int greater_before = s_i32_ld_g(gen_addr((int5){column + 4, request, 0, 0, 0}, meta));
                int equal = s_i32_ld_g(gen_addr((int5){column + 5, request, 0, 0, 0}, meta));
                int written = greater_before + (equal < equal_budget ? equal : equal_budget);
                for (int part = 0; part < 2; ++part) {
                    const unsigned above = part ? above_high : above_low;
                    unsigned kept = above;
                    // Blocks at the threshold (rare: exact ties) are kept in index order while the budget lasts.
                    unsigned at = part ? at_high : at_low;
                    while (at) {
                        const int bit = s_u32_find_first(at, SW_FIND_ONE | SW_LSB);
                        at &= at - 1;
                        if (equal++ < equal_budget) kept |= 1u << bit;
                    }
                    const int first_block = chunk * 64 + part * 32;
                    // Four kept blocks a step: their table loads issue before their stores.
                    while (kept) {
                        const int b0 = s_u32_find_first(kept, SW_FIND_ONE | SW_LSB);
                        kept &= kept - 1;
                        const bool p1 = kept != 0;
                        const int b1 = p1 ? s_u32_find_first(kept, SW_FIND_ONE | SW_LSB) : b0;
                        kept &= kept - 1;
                        const bool p2 = kept != 0;
                        const int b2 = p2 ? s_u32_find_first(kept, SW_FIND_ONE | SW_LSB) : b0;
                        kept &= kept - 1;
                        const bool p3 = kept != 0;
                        const int b3 = p3 ? s_u32_find_first(kept, SW_FIND_ONE | SW_LSB) : b0;
                        kept &= kept - 1;
                        const int64 s0 = v_i32_ld_tnsr_b((int5){(first_block + b0) * 4, table_row, 0, 0, 0}, token_slots);
                        const int64 s1 = v_i32_ld_tnsr_b((int5){(first_block + b1) * 4, table_row, 0, 0, 0}, token_slots);
                        const int64 s2 = v_i32_ld_tnsr_b((int5){(first_block + b2) * 4, table_row, 0, 0, 0}, token_slots);
                        const int64 s3 = v_i32_ld_tnsr_b((int5){(first_block + b3) * 4, table_row, 0, 0, 0}, token_slots);
                        // Complete groups lie below seq_lengths: no token of a kept block is past it.
                        v_i32_st_tnsr_partial((int5){written * 4, request, 0, 0, 0}, out, s0, 3, 0);
                        v_i32_st_tnsr_partial((int5){written * 4 + 4, request, 0, 0, 0}, out, s1, 3, 0, 0, p1);
                        v_i32_st_tnsr_partial((int5){written * 4 + 8, request, 0, 0, 0}, out, s2, 3, 0, 0, p2);
                        v_i32_st_tnsr_partial((int5){written * 4 + 12, request, 0, 0, 0}, out, s3, 3, 0, 0, p3);
                        written += 1 + (int)p1 + (int)p2 + (int)p3;
                    }
                }
            }
        }
    }
}
