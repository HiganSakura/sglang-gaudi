// SPDX-License-Identifier: Apache-2.0
// QSA block selection for long prefill rows, pass 2 from bit masks: the kept blocks are read off per-block masks the
// graph packed, so a row costs its mask summary and its kept blocks, not its width.
//   lengths [B] I32 (complete groups), positions [B] I32 (each row's last position), seq_lengths [B] I32,
//   known [B, *] I32 ([1]: how many visible blocks score above the row's block_topk-th largest score),
//   above [B, S] I32 and at [B, S] I32 (bit i of word w: block 16 superblocks[w] + i is visible and scores above / at
//   that threshold), summary [B, S / 16] I32 (bit j of word s: word 16 s + j of above | at is not 0), superblocks
//   [B, S] I32 (ascending: the row's candidate superblocks of 16 blocks, holding every block at or above the
//   threshold), token_slots [B or 1, T] I32 -> out [B, 4K + 3] I32, exactly qsa_select_emit_gaudi2.c's: the kept blocks' 4 cache
//   rows at 4j .. 4j + 3 (j the block's rank in index order among the kept), the open group's tokens at 4K .. 4K + 2,
//   -1 for none. Kept = blocks above the threshold, then the first blocks at it in index order up to K. A row with
//   lengths[r] <= K keeps blocks 0 .. lengths[r] - 1. Index space [B].
void main(tensor lengths, tensor positions, tensor seq_lengths, tensor known, tensor above, tensor at, tensor summary,
          tensor superblocks, tensor token_slots, tensor out, int block_topk) {
    const int5 begin = get_index_space_offset();
    const int5 end = begin + get_index_space_size();
    const int64 lanes = (int64)V_LANE_ID_32;
    const int token_topk = block_topk * 4;
    const bool shared_table = get_dim_size(token_slots, 1) == 1;
    const int summary_words = get_dim_size(summary, 0);
    for (int request = begin[0]; request < end[0]; ++request) {
        const int table_row = shared_table ? 0 : request;
        const int length = s_i32_ld_g(gen_addr((int5){request, 0, 0, 0, 0}, lengths));
        const int seq = s_i32_ld_g(gen_addr((int5){request, 0, 0, 0, 0}, seq_lengths));
        const int visible = s_i32_ld_g(gen_addr((int5){request, 0, 0, 0, 0}, positions)) + 1;
        {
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
            for (int column = 0; column < token_topk; column += 64) {
                const int64 token = lanes + column;
                const int64 slots = v_i32_ld_tnsr_b((int5){column, table_row, 0, 0, 0}, token_slots);
                v_i32_st_tnsr((int5){column, request, 0, 0, 0}, out,
                              v_i32_mov_vb(slots, 0, (int64)-1, v_i32_cmp_less_b(token, direct), 0));
            }
            continue;
        }
        const int greater_total = s_i32_ld_g(gen_addr((int5){1, request, 0, 0, 0}, known));
        const int equal_budget = block_topk - greater_total;
        int equal = 0;
        int written = 0;
        for (int s = 0; s < summary_words; ++s) {
            unsigned words = s_u32_ld_g(gen_addr((int5){s, request, 0, 0, 0}, summary)) & 0xffffu;
            while (words) {
                const int w = s * 16 + s_u32_find_first(words, SW_FIND_ONE | SW_LSB);
                words &= words - 1;
                const int first_block = s_i32_ld_g(gen_addr((int5){w, request, 0, 0, 0}, superblocks)) * 16;
                unsigned kept = s_u32_ld_g(gen_addr((int5){w, request, 0, 0, 0}, above)) & 0xffffu;
                // Blocks at the threshold (rare: exact ties) are kept in index order while the budget lasts.
                unsigned ties = s_u32_ld_g(gen_addr((int5){w, request, 0, 0, 0}, at)) & 0xffffu;
                while (ties) {
                    const int b = s_u32_find_first(ties, SW_FIND_ONE | SW_LSB);
                    ties &= ties - 1;
                    if (equal++ < equal_budget) kept |= 1u << b;
                }
                while (kept) {
                    const int block = first_block + s_u32_find_first(kept, SW_FIND_ONE | SW_LSB);
                    kept &= kept - 1;
                    const int64 slots = v_i32_ld_tnsr_b((int5){block * 4, table_row, 0, 0, 0}, token_slots);
                    // Complete groups lie below seq_lengths: no token of a kept block is past it.
                    v_i32_st_tnsr_partial((int5){written * 4, request, 0, 0, 0}, out, slots, 3, 0);
                    ++written;
                }
            }
        }
    }
}
