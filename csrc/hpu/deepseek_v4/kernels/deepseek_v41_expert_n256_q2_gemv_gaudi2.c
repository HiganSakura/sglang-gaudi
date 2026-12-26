// SPDX-License-Identifier: Apache-2.0
// One activation row a route times its two-bit N256 expert, straight from the planes: the q2 decoder's weights
// (deepseek_v41_expert_n256_q2_fp8) multiplied without writing them. A route's FP8 decode plus batch GEMM wrote and
// read ~17.7 MB an expert for one row, and an empty slot (id -1) still paid the GEMM; here an empty slot returns.
//
// ids    I32 [slots]: the route's local expert, -1 for none (its output is not written; the scale kernels zero it).
// x      F32 [K, 1, slots]: the route's activation row (the FP8 activation, exact in F32), unscaled.
// q      I8 [E, N/256, K*64] and planes I8 [E, N/256, K*8]: as the q2 decoder reads them.
// output F32 [N, 1, slots]: the product the batch GEMM wrote, so the scale and SiLU kernels read it unchanged.
//
// A weight is sign * {1, 4} * grid * 2^(delta/8): the grid (1 or 1.5, E2M1 {1, 4} or {1.5, 6}) and the FP8 exponent
// offset delta are one byte per 32-K group and output column, so a group sums x * (+-1 | +-4) and scales once.
// Index space: (N/256 blocks, slots).
void main(tensor ids, tensor x, tensor q, tensor planes, tensor output)
{
    const int5 start = get_index_space_offset();
    const int5 end = start + get_index_space_size();
    const int experts = get_dim_size(q, 2);
    const int groups = get_dim_size(x, 0) / 32;
    for (int slot = start[1]; slot < end[1]; ++slot) {
        const int expert = s_i32_ld_g(gen_addr((int5){slot}, ids));
        if (expert < 0 || expert >= experts)
            continue;
        for (int block = start[0]; block < end[0]; ++block) {
            // Four quarters of the block's 256 output columns, 64 F32 lanes each.
            float64 acc0 = 0, acc1 = 0, acc2 = 0, acc3 = 0;
            for (int group = 0; group < groups; ++group) {
                float64 sum0 = 0, sum1 = 0, sum2 = 0, sum3 = 0;
                int5 source = {group * 2048, block, expert};
                #pragma loop_unroll(2)
                for (int part = 0; part < 8; ++part) {
                    const uint64 p0 = v_u32_ld_tnsr_b(source, q, SW_UNPACK | SW_UNPCK_8_TO_32);
                    source[0] += 64;
                    const uint64 p1 = v_u32_ld_tnsr_b(source, q, SW_UNPACK | SW_UNPCK_8_TO_32);
                    source[0] += 64;
                    const uint64 p2 = v_u32_ld_tnsr_b(source, q, SW_UNPACK | SW_UNPCK_8_TO_32);
                    source[0] += 64;
                    const uint64 p3 = v_u32_ld_tnsr_b(source, q, SW_UNPACK | SW_UNPCK_8_TO_32);
                    source[0] += 64;
                    #pragma loop_unroll(4)
                    for (int t = 0; t < 4; ++t) {
                        const float xk = s_f32_ld_g(gen_addr((int5){group * 32 + part * 4 + t, 0, slot}, x));
                        const int shift = 2 * t;
                        // Bit 2t: magnitude 4 (exponent + 2); bit 2t + 1: sign. 0x3F800000 is 1.0f.
                        const uint64 w0 = ((p0 >> shift & 1) << 24) + ((p0 >> (shift + 1) & 1) << 31) + 0x3F800000;
                        const uint64 w1 = ((p1 >> shift & 1) << 24) + ((p1 >> (shift + 1) & 1) << 31) + 0x3F800000;
                        const uint64 w2 = ((p2 >> shift & 1) << 24) + ((p2 >> (shift + 1) & 1) << 31) + 0x3F800000;
                        const uint64 w3 = ((p3 >> shift & 1) << 24) + ((p3 >> (shift + 1) & 1) << 31) + 0x3F800000;
                        sum0 = v_f32_mac_b(*((float64*)&w0), xk, sum0);
                        sum1 = v_f32_mac_b(*((float64*)&w1), xk, sum1);
                        sum2 = v_f32_mac_b(*((float64*)&w2), xk, sum2);
                        sum3 = v_f32_mac_b(*((float64*)&w3), xk, sum3);
                    }
                }
                // grid * 2^(delta/8) per column: delta is the byte's 0xF8 part, the grid its bit 0.
                int5 meta = {group * 256, block, expert};
                const uint64 m0 = v_u32_ld_tnsr_b(meta, planes, SW_UNPACK | SW_UNPCK_8_TO_32);
                meta[0] += 64;
                const uint64 m1 = v_u32_ld_tnsr_b(meta, planes, SW_UNPACK | SW_UNPCK_8_TO_32);
                meta[0] += 64;
                const uint64 m2 = v_u32_ld_tnsr_b(meta, planes, SW_UNPACK | SW_UNPCK_8_TO_32);
                meta[0] += 64;
                const uint64 m3 = v_u32_ld_tnsr_b(meta, planes, SW_UNPACK | SW_UNPCK_8_TO_32);
                const uint64 e0 = ((m0 & 0xF8) << 20) + ((m0 & 1) << 22) + 0x3F800000;
                const uint64 e1 = ((m1 & 0xF8) << 20) + ((m1 & 1) << 22) + 0x3F800000;
                const uint64 e2 = ((m2 & 0xF8) << 20) + ((m2 & 1) << 22) + 0x3F800000;
                const uint64 e3 = ((m3 & 0xF8) << 20) + ((m3 & 1) << 22) + 0x3F800000;
                acc0 = v_f32_mac_b(sum0, *((float64*)&e0), acc0);
                acc1 = v_f32_mac_b(sum1, *((float64*)&e1), acc1);
                acc2 = v_f32_mac_b(sum2, *((float64*)&e2), acc2);
                acc3 = v_f32_mac_b(sum3, *((float64*)&e3), acc3);
            }
            int5 destination = {block * 256, 0, slot};
            v_f32_st_tnsr(destination, output, acc0);
            destination[0] += 64;
            v_f32_st_tnsr(destination, output, acc1);
            destination[0] += 64;
            v_f32_st_tnsr(destination, output, acc2);
            destination[0] += 64;
            v_f32_st_tnsr(destination, output, acc3);
        }
    }
}
