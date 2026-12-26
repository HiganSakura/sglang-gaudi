// SPDX-License-Identifier: Apache-2.0
// Routed-expert FP8 GEMV for decode: each (route, K split, N block) reads its expert's weights in place, by the
// expert id the router wrote, so no gathered copy of the weights is ever made.
//
//   out[s, r, o] = x_scale[row(r)] * w_scale[e(r), o] * sum_{k in split s} x[row(r), pos(k)] * w[e(r), k, n(o)]
//
// e(r) = ids[r]; row(r) = r / (routes / rows of x): a token's row for the gate/up projection (x = [T, K]), the
// route's own row for the down projection (x = [T * top_k, K]). Rows k..k+3 (k a multiple of 4) read x at
// X_FIRST(k) + i * X_STEP. x and w are E4M3 (x quantized per row as the MME
// path does). Weights are stored with N contiguous ("lanes along N"): the product is a scalar x[k] times a 256-lane
// weight row, accumulated in FP32 by v_f8_mac_acc32 (FP8 products are exact in FP32, so the sum differs from the
// MME's only by summation order), and no lane reduction is needed. The caller sums the K splits.
//
// On Gaudi2's TPC the E4M3 type is "f8" (minifloat); "h8" (minihalf) is E5M2. A scalar operand reaches the vector
// unit as its whole 32-bit register, lane i taking byte i % 4, so x[k]'s byte goes in all four.
//
// Lane order: the FP32 accumulation of 256 FP8 lanes puts weight lane 4 l + q in lane l of vector q, and vector q is
// stored at o = 64 q + l of its 256 block, so output o holds weight lane n(o) = 4 (o % 64) + o / 64 (per 256 block;
// call this sigma). w_scale is given in output order. The gate/up projection stores its weights in natural order,
// so its output is in sigma order; moe_fp8_act_gaudi2.c turns it into the down projection's input in natural order;
// the down projection stores its weight lanes in sigma's inverse, so its output is in natural order.
//
// Each iteration issues four k rows' loads (16 vectors) before their MACs (one row an iteration ran at 30 cycles a
// row whatever its width; two rows doubled the rate, four gained nothing more). WEIGHT_COORD(n, k, e) gives the weight coordinate: [E * N / weight_n, K, weight_n] (expert-major) or [K, E, N]
// (hidden-major).
// A point owns 1024 outputs (four vectors of 256 lanes) of one split of one route.

static inline minifloat broadcast_byte(unsigned char byte)
{
    unsigned int word = (unsigned int)byte * 0x01010101u;
    return *(minifloat*)&word;
}

static inline void store_scaled(
    float256 acc, int o, int expert, int route, int split, float x_multiplier, tensor w_scale, tensor output)
{
    int5 s_coord = {o, expert, 0, 0, 0};
    int5 o_coord = {o, route, split, 0, 0};
    v_f32_st_tnsr(o_coord, output, acc.v1 * (v_f32_ld_tnsr_b(s_coord, w_scale) * x_multiplier));
    s_coord[0] += 64;
    o_coord[0] += 64;
    v_f32_st_tnsr(o_coord, output, acc.v2 * (v_f32_ld_tnsr_b(s_coord, w_scale) * x_multiplier));
    s_coord[0] += 64;
    o_coord[0] += 64;
    v_f32_st_tnsr(o_coord, output, acc.v3 * (v_f32_ld_tnsr_b(s_coord, w_scale) * x_multiplier));
    s_coord[0] += 64;
    o_coord[0] += 64;
    v_f32_st_tnsr(o_coord, output, acc.v4 * (v_f32_ld_tnsr_b(s_coord, w_scale) * x_multiplier));
}

void main(tensor x, tensor x_scale, tensor weight, tensor w_scale, tensor ids, tensor output)
{
    const int5 begin = get_index_space_offset();
    const int5 end = begin + get_index_space_size();
    const int k_total = get_dim_size(x, 0);
    const int x_rows = get_dim_size(x, 1);
    const int routes = get_dim_size(ids, 0);
    const int splits = get_dim_size(output, 2);
    // Expert-major weights may hold an expert's N in blocks ([E * N / weight_n, K, weight_n]).
    const int weight_n = get_dim_size(weight, 0);
    const int weight_blocks = get_dim_size(output, 0) / weight_n;
    (void)weight_blocks;
    const int routes_per_row = routes / x_rows;

    for (int route = begin[2]; route < end[2]; ++route) {
        int5 id_coord = {route, 0, 0, 0, 0};
        const int expert = s_i32_ld_g(gen_addr(id_coord, ids));
        const int row = route / routes_per_row;
        int5 xs_coord = {row, 0, 0, 0, 0};
        const float x_multiplier = s_f32_ld_g(gen_addr(xs_coord, x_scale));
        for (int split = begin[1]; split < end[1]; ++split) {
            // Split bounds on multiples of 4, so any split count divides the work evenly enough.
            const int k_begin = (split * k_total / splits) & ~3;
            const int k_end = split + 1 == splits ? k_total : ((split + 1) * k_total / splits) & ~3;
            for (int block = begin[0]; block < end[0]; ++block) {
                const int n0 = block * 1024;
                float256 acc0 = {0};
                float256 acc1 = {0};
                float256 acc2 = {0};
                float256 acc3 = {0};
                for (int k = k_begin; k < k_end; k += 4) {
                    int5 xc = {X_FIRST(k), row, 0, 0, 0};
                    const minifloat x0 = broadcast_byte(s_u8_ld_g(gen_addr(xc, x)));
                    xc[0] += X_STEP;
                    const minifloat x1 = broadcast_byte(s_u8_ld_g(gen_addr(xc, x)));
                    xc[0] += X_STEP;
                    const minifloat x2 = broadcast_byte(s_u8_ld_g(gen_addr(xc, x)));
                    xc[0] += X_STEP;
                    const minifloat x3 = broadcast_byte(s_u8_ld_g(gen_addr(xc, x)));
                    int5 a = WEIGHT_COORD(n0, k, expert);
                    int5 b = WEIGHT_COORD(n0, k + 1, expert);
                    int5 c = WEIGHT_COORD(n0, k + 2, expert);
                    int5 d = WEIGHT_COORD(n0, k + 3, expert);
                    const minifloat256 a0 = v_f8_ld_tnsr_b(a, weight);
                    const minifloat256 b0 = v_f8_ld_tnsr_b(b, weight);
                    const minifloat256 c0 = v_f8_ld_tnsr_b(c, weight);
                    const minifloat256 d0 = v_f8_ld_tnsr_b(d, weight);
                    a[0] += 256;
                    b[0] += 256;
                    c[0] += 256;
                    d[0] += 256;
                    const minifloat256 a1 = v_f8_ld_tnsr_b(a, weight);
                    const minifloat256 b1 = v_f8_ld_tnsr_b(b, weight);
                    const minifloat256 c1 = v_f8_ld_tnsr_b(c, weight);
                    const minifloat256 d1 = v_f8_ld_tnsr_b(d, weight);
                    a[0] += 256;
                    b[0] += 256;
                    c[0] += 256;
                    d[0] += 256;
                    const minifloat256 a2 = v_f8_ld_tnsr_b(a, weight);
                    const minifloat256 b2 = v_f8_ld_tnsr_b(b, weight);
                    const minifloat256 c2 = v_f8_ld_tnsr_b(c, weight);
                    const minifloat256 d2 = v_f8_ld_tnsr_b(d, weight);
                    a[0] += 256;
                    b[0] += 256;
                    c[0] += 256;
                    d[0] += 256;
                    const minifloat256 a3 = v_f8_ld_tnsr_b(a, weight);
                    const minifloat256 b3 = v_f8_ld_tnsr_b(b, weight);
                    const minifloat256 c3 = v_f8_ld_tnsr_b(c, weight);
                    const minifloat256 d3 = v_f8_ld_tnsr_b(d, weight);
                    acc0 = v_f8_mac_acc32_b(a0, x0, acc0);
                    acc1 = v_f8_mac_acc32_b(a1, x0, acc1);
                    acc2 = v_f8_mac_acc32_b(a2, x0, acc2);
                    acc3 = v_f8_mac_acc32_b(a3, x0, acc3);
                    acc0 = v_f8_mac_acc32_b(b0, x1, acc0);
                    acc1 = v_f8_mac_acc32_b(b1, x1, acc1);
                    acc2 = v_f8_mac_acc32_b(b2, x1, acc2);
                    acc3 = v_f8_mac_acc32_b(b3, x1, acc3);
                    acc0 = v_f8_mac_acc32_b(c0, x2, acc0);
                    acc1 = v_f8_mac_acc32_b(c1, x2, acc1);
                    acc2 = v_f8_mac_acc32_b(c2, x2, acc2);
                    acc3 = v_f8_mac_acc32_b(c3, x2, acc3);
                    acc0 = v_f8_mac_acc32_b(d0, x3, acc0);
                    acc1 = v_f8_mac_acc32_b(d1, x3, acc1);
                    acc2 = v_f8_mac_acc32_b(d2, x3, acc2);
                    acc3 = v_f8_mac_acc32_b(d3, x3, acc3);
                }
                store_scaled(acc0, n0, expert, route, split, x_multiplier, w_scale, output);
                store_scaled(acc1, n0 + 256, expert, route, split, x_multiplier, w_scale, output);
                store_scaled(acc2, n0 + 512, expert, route, split, x_multiplier, w_scale, output);
                store_scaled(acc3, n0 + 768, expert, route, split, x_multiplier, w_scale, output);
            }
        }
    }
}
