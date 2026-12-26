// SPDX-License-Identifier: Apache-2.0
// Gated-residual hyper-connection mix (python/sglang/srt/layers/hyperconnection.py GatedResidual._mix_from_down),
// everything after the up projection in one node:
//   mixed = mean over the S streams of sigmoid(up) * normed
// with BF16 rounding where the eager graph rounds (the sigmoid, the product, the mean).
//
//   up [T, S*H] BF16 (the up projection's output), normed [T, S*H] BF16 -> mixed [T, H] BF16
//
// A point owns 256 hidden columns of a token (two 128-lane tiles); S == HC_STREAMS. A tile's 2 S loads are issued
// before their uses, so their latencies overlap.
#define HC_STREAMS 4

static inline float64 bf16_round(float64 value)
{
    float64_pair_t pair;
    pair.v1 = value;
    pair.v2 = value;
    return v_convert_bf16_to_f32_all_b(v_convert_f32_to_bf16_all_b(pair)).v1;
}

void main(tensor up, tensor normed, tensor mixed, float inverse_streams)
{
    const int5 begin = get_index_space_offset();
    const int5 end = begin + get_index_space_size();
    const int hidden = get_dim_size(mixed, 0);

    for (int token = begin[1]; token < end[1]; ++token) {
        for (int chunk = begin[0]; chunk < end[0]; ++chunk) {
#pragma unroll
            for (int part = 0; part < 2; ++part) {
                const int column = 256 * chunk + 128 * part;
                bfloat128 u[HC_STREAMS], n[HC_STREAMS];
#pragma unroll
                for (int stream = 0; stream < HC_STREAMS; ++stream) {
                    const int5 coord = {stream * hidden + column, token, 0, 0, 0};
                    u[stream] = v_bf16_ld_tnsr_b(coord, up);
                    n[stream] = v_bf16_ld_tnsr_b(coord, normed);
                }
                float64 sum1 = 0, sum2 = 0;
#pragma unroll
                for (int stream = 0; stream < HC_STREAMS; ++stream) {
                    const float64_pair_t uf = v_convert_bf16_to_f32_all_b(u[stream]);
                    const float64_pair_t nf = v_convert_bf16_to_f32_all_b(n[stream]);
                    sum1 += bf16_round(bf16_round(v_sigmoid_f32(uf.v1)) * nf.v1);
                    sum2 += bf16_round(bf16_round(v_sigmoid_f32(uf.v2)) * nf.v2);
                }
                float64_pair_t result;
                result.v1 = sum1 * inverse_streams;
                result.v2 = sum2 * inverse_streams;
                const int5 oc = {column, token, 0, 0, 0};
                v_bf16_st_tnsr(oc, mixed, v_convert_f32_to_bf16_all_b(result));
            }
        }
    }
}
