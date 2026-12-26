// SPDX-License-Identifier: Apache-2.0
// Probe: one TPC member spins on an int32 in HBM until it reaches a target; the host writes it by DMA.
//   flag:   int32[64] in HBM; flag[0] is the value polled.
//   params: int32[64], read once: [0] target, [1] mode, [2] iteration cap.
//           mode 0: plain ld_g; 1: cache_invalidate before every ld_g; 2: ld_g with SW_L0CS;
//           3: cache_invalidate(D, SB, prefetcher) then ld_g SW_L0CS; 4: the same invalidate then a plain ld_g.
//   result: int32[64], device: [0] iterations, [1] the last value seen, [2] 1 if the target was reached.
void main(tensor flag, tensor params, tensor result)
{
    const int5 origin = {0, 0, 0, 0, 0};
    const int target = s_i32_ld_g(gen_addr(origin, params));
    const int mode = s_i32_ld_g(gen_addr((int5){1, 0, 0, 0, 0}, params));
    const int cap = s_i32_ld_g(gen_addr((int5){2, 0, 0, 0, 0}, params));
    __global__ void* address = gen_addr(origin, flag);
    int seen = 0;
    int iterations = 0;
    while (iterations < cap) {
        if (mode == 1) cache_invalidate();
        if (mode >= 3) cache_invalidate(SW_D | SW_SB | SW_RST_D_PREF);
        seen = (mode == 2 || mode == 3) ? s_i32_ld_g(address, SW_L0CS) : s_i32_ld_g(address);
        ++iterations;
        if (seen >= target) break;
    }
    s_i32_st_g(gen_addr(origin, result), iterations);
    s_i32_st_g(gen_addr((int5){1, 0, 0, 0, 0}, result), seen);
    s_i32_st_g(gen_addr((int5){2, 0, 0, 0, 0}, result), seen >= target ? 1 : 0);
}
