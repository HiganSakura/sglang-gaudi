// SPDX-License-Identifier: Apache-2.0
// Two-bit N256 experts (python/.../dsv4/expert_q2.py) decoded to FP8 E4M3, the q2 twin of
// deepseek_v41_expert_n256_fp8: the same index space, lookup table and output.
//
// q      I8 [E, N/256, K*64]: per 32-K group, 8 vectors of 256 bytes; byte j of vector m holds the codes of
//        output row 256*block + j at K = 32*group + 4*m + t in bits 2t (magnitude) and 2t + 1 (sign).
// planes I8 [E, N/256, K*8]: per group, 256 bytes; byte j is the FP8 exponent offset (a multiple of 8, as
//        the MXFP4 planes' second half) plus the grid bit: 0 is E2M1 {1, 4}, 1 is {1.5, 6}.
// A code c of grid g is the MXFP4 nibble (c << 2) | 2 | g, so the MXFP4 table encodes it unchanged; no
// two-bit level is zero, so every weight takes the exponent offset.
void main(tensor ids, tensor q, tensor planes, tensor lookup, tensor output)
{
    const int5 start = get_index_space_offset();
    const int5 end = start + get_index_space_size();
    const int experts = get_dim_size(q, 2);
    const uchar256 table = v_u8_ld_tnsr_b((int5){0}, lookup);
    const int first_group = start[2] * 4;
    const int last_group = end[2] * 4;
    for (int slot = start[1]; slot < end[1]; ++slot) {
        const int expert = s_i32_ld_g(gen_addr((int5){slot}, ids));
        // An expert held elsewhere (id -1) is not decoded and not written: the scale kernels zero its slot whatever
        // its product holds, and zero-filling cost as much as decoding (one store per K row either way).
        if (expert < 0 || expert >= experts)
            continue;
        for (int block = start[0]; block < end[0]; ++block) {
            for (int group = first_group; group < last_group; ++group) {
                const uchar256 meta = v_u8_ld_tnsr_b((int5){group * 256, block, expert}, planes);
                const uchar256 delta = meta & 0xF8;
                // 0x80 enables every shuffle lane, as the MXFP4 decoder's direction does.
                const uchar256 grid = (meta & 1) | 0x82;
                int5 source = {group * 2048, block, expert};
                int5 destination = {block * 256, group * 32, slot};
                #pragma unroll (2)
                for (int part = 0; part < 8; ++part) {
                    const uchar256 packed = v_u8_ld_tnsr_b(source, q);
                    source[0] += 256;
                    const uchar256 d0 = ((packed << 2) & 0x0C) | grid;
                    const uchar256 d1 = (packed & 0x0C) | grid;
                    const uchar256 d2 = ((packed >> 2) & 0x0C) | grid;
                    const uchar256 d3 = ((packed >> 4) & 0x0C) | grid;
                    const uchar256 e0 = v_u8_shuffle_b(table, d0, 0, d0) + delta;
                    const uchar256 e1 = v_u8_shuffle_b(table, d1, 0, d1) + delta;
                    const uchar256 e2 = v_u8_shuffle_b(table, d2, 0, d2) + delta;
                    const uchar256 e3 = v_u8_shuffle_b(table, d3, 0, d3) + delta;
                    v_f8_st_tnsr(destination, output, *((minifloat256*)&e0));
                    destination[1] += 1;
                    v_f8_st_tnsr(destination, output, *((minifloat256*)&e1));
                    destination[1] += 1;
                    v_f8_st_tnsr(destination, output, *((minifloat256*)&e2));
                    destination[1] += 1;
                    v_f8_st_tnsr(destination, output, *((minifloat256*)&e3));
                    destination[1] += 1;
                }
            }
        }
    }
}
