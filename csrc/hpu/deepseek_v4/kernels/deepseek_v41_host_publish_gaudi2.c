/**********************************************************************
Copyright (c) 2026 Habana Labs. All rights reserved.

Redistribution and use in source and binary forms, with or without
modification, are permitted provided that the conditions in the project
license are met.
********************************************************************/

// The decode step's publish to the host: a layer's MoE rows into the layer's mailbox. The sequence number is the
// layer's flag plus one: the flag holds the last one the host answered, so it needs no step argument, and a publish
// whose answer was lost is published again under the same number.
// A TPC kernel's stores reach the host's DMA in no particular order and with delays of milliseconds - across store
// types, across cache_flush, past the kernel's completion and a dependent kernel (tests/test_host_wait.py caught a
// trailer landing 20 ms after the doorbell, 2026-11-09). So nothing written last can vouch for the rest; the host
// verifies content instead: every row carries its 64 lane sums (int32 wrap) plus the sequence number, the header
// carries the sum of its words plus the sequence number, and the host copies again until the data it holds matches
// its checksums for the sequence the doorbell announced. Stale data never matches a new sequence.
// Mailbox (int32 words; the host server reads the same layout, rust/sglang-hpu-moe/src/mailbox.rs):
//   [64] rows R; [65] header checksum; [128 + 6r + k] ids; [512 + 6r + k] weights (f32 bits);
//   [896 + 2560r ...] x row r (bf16 pairs); [164800 + 64r + l] lane l's sum over row r, plus the sequence.
//   mailbox: int32[168896]; flag: int32[64]; ids: int32 [6, R]; weights: f32 [6, R]; x: bf16 [5120, R].
//   table: int32[E], the layer's placement: global expert id -> slot on the card, or -1 for one the host computes.
//   output: int32[64], [0] = the sequence number; deepseek_v41_host_ring_gaudi2 rings the doorbell with it.
// With every routed expert on the card there is nothing for the host to compute (read here, not in graph ops: three
// small nodes a layer to compute it cost the step more than the skipped round trips saved): the kernel writes nothing
// and returns token 0, which
// rings doorbell 0 (the host answers nothing) and lets the wait pass the card's rows through. The mailbox keeps the
// last answered publish, whose checksums are for its own sequence, so no later sequence can be read from it.
#define PUBLISH_TOPK 6
#define PUBLISH_COUNT 64
#define PUBLISH_CHECK 65
#define PUBLISH_IDS 128
#define PUBLISH_WEIGHTS 512
#define PUBLISH_ROWS 896
#define PUBLISH_HIDDEN 5120
#define PUBLISH_ROW_WORDS (PUBLISH_HIDDEN / 2)
#define PUBLISH_SUMS (PUBLISH_ROWS + 64 * PUBLISH_ROW_WORDS + 64)

void main(tensor mailbox, tensor flag, tensor ids, tensor weights, tensor x, tensor table, tensor token)
{
    const int5 origin = {0, 0, 0, 0, 0};
    const int rows = get_dim_size(x, 1);
    int missing = 0;
    for (int row = 0; row < rows; ++row) {
        for (int k = 0; k < PUBLISH_TOPK; ++k) {
            const int id = s_i32_ld_g(gen_addr((int5){k, row, 0, 0, 0}, ids));
            if (s_i32_ld_g(gen_addr((int5){id, 0, 0, 0, 0}, table)) < 0) {
                missing = 1;
            }
        }
    }
    if (missing == 0) {
        s_i32_st_g(gen_addr(origin, token), 0);
        cache_flush();
        return;
    }
    const int sequence = s_i32_ld_g(gen_addr(origin, flag), SW_L0CS) + 1;

    int check = sequence + rows;
    for (int row = 0; row < rows; ++row) {
        for (int k = 0; k < PUBLISH_TOPK; ++k) {
            const int5 at = {k, row, 0, 0, 0};
            const int slot = row * PUBLISH_TOPK + k;
            const int id = s_i32_ld_g(gen_addr(at, ids));
            const int weight = as_int(s_f32_ld_g(gen_addr(at, weights)));
            s_i32_st_g(gen_addr((int5){PUBLISH_IDS + slot, 0, 0, 0, 0}, mailbox), id);
            s_i32_st_g(gen_addr((int5){PUBLISH_WEIGHTS + slot, 0, 0, 0, 0}, mailbox), weight);
            check += id + weight;
        }
    }
    s_i32_st_g(gen_addr((int5){PUBLISH_COUNT, 0, 0, 0, 0}, mailbox), rows);
    s_i32_st_g(gen_addr((int5){PUBLISH_CHECK, 0, 0, 0, 0}, mailbox), check);

    for (int row = 0; row < rows; ++row) {
        int64 sums = sequence;
        for (int block = 0; block < PUBLISH_HIDDEN / 128; ++block) {
            const bfloat128 value = v_bf16_ld_tnsr_b((int5){block * 128, row, 0, 0, 0}, x);
            const int64 words = as_int64(value);
            v_i32_st_tnsr((int5){PUBLISH_ROWS + row * PUBLISH_ROW_WORDS + block * 64, 0, 0, 0, 0}, mailbox, words);
            sums = sums + words;
        }
        v_i32_st_tnsr((int5){PUBLISH_SUMS + row * 64, 0, 0, 0, 0}, mailbox, sums);
    }
    s_i32_st_g(gen_addr(origin, token), sequence);
    cache_flush();
}
