# The attention block's output tail, from attention.py::_finish_output.
#
#   rotated  = rope_inverse(mla_out, positions, table)
#   grouped  = rotated.reshape(T, groups, heads//groups * HEAD_DIM)
#   proj_g   = grouped[:, g] @ wo_a[g].T          -- one per group
#   flat     = cat(proj_0..proj_7, dim=1)
#   out      = F.linear(flat, wo_b)
#
# project_output takes the grouped-matmul branch because wo_a_scale is
# None -- woa_fp8_roundtrip_wide is not in the library -- and
# project_output_consumer is a plain F.linear for the same reason with
# wo_b_scale and dense_fp8. So the whole tail is views, one rope and nine
# matmuls.
#
# heads=8 (n_local_heads = 64 // attn_tp_size), groups=8 (o_groups),
# HEAD_DIM=512, so a group is 8/8 * 512 = 512 wide. This said 32 until the
# block spec and the decode capture both disagreed with it.
# is 4*512=2048 wide and the flattened width is 8*1024=8192.
#
# Shapes are TORCH order; the generator reverses them. slice takes
# synSliceParams (axes, starts, ends, steps -- 5 unsigned each).

tensor mla_out 1x8x512 bf16 4
tensor positions 1 i32 5
tensor table 512x64 f32 6
tensor rotated 1x8x512 bf16 7
tensor grouped 1x8x512 bf16 8
tensor slice0 1x1x512 bf16 9
tensor flat0 1x512 bf16 10
tensor proj0    1x1024 bf16 11
tensor slice1 1x1x512 bf16 12
tensor flat1 1x512 bf16 13
tensor proj1    1x1024 bf16 14
tensor slice2 1x1x512 bf16 15
tensor flat2 1x512 bf16 16
tensor proj2    1x1024 bf16 17
tensor slice3 1x1x512 bf16 18
tensor flat3 1x512 bf16 19
tensor proj3    1x1024 bf16 20
tensor slice4 1x1x512 bf16 21
tensor flat4 1x512 bf16 22
tensor proj4    1x1024 bf16 23
tensor slice5 1x1x512 bf16 24
tensor flat5 1x512 bf16 25
tensor proj5    1x1024 bf16 26
tensor slice6 1x1x512 bf16 27
tensor flat6 1x512 bf16 28
tensor proj6    1x1024 bf16 29
tensor slice7 1x1x512 bf16 30
tensor flat7 1x512 bf16 31
tensor proj7    1x1024 bf16 32
tensor cat1   1x2048 bf16 33
tensor cat2   1x3072 bf16 34
tensor cat3   1x4096 bf16 35
tensor cat4   1x5120 bf16 36
tensor cat5   1x6144 bf16 37
tensor cat6   1x7168 bf16 38
tensor flat   1x8192 bf16 39
tensor weights.wo_a 8192x512 bf16 40
tensor wo_b 5120x8192 bf16 41
tensor out 1x5120 bf16 42

node custom_deepseek_v41_rope_inverse_bf16_gaudi2 mla_out,positions,table -> rotated
node reshape rotated -> grouped
node slice grouped -> slice0   i32=0 i32=1 i32=2 i32=3 i32=4 i32=0 i32=0 i32=0 i32=0 i32=0 i32=512 i32=1 i32=1 i32=0 i32=0 i32=1 i32=1 i32=1 i32=1 i32=1
node reshape slice0 -> flat0
node gemm flat0,wo_a_g0 -> proj0   u8=0 u8=1
node slice grouped -> slice1   i32=0 i32=1 i32=2 i32=3 i32=4 i32=0 i32=1 i32=0 i32=0 i32=0 i32=512 i32=2 i32=1 i32=0 i32=0 i32=1 i32=1 i32=1 i32=1 i32=1
node reshape slice1 -> flat1
node gemm flat1,wo_a_g1 -> proj1   u8=0 u8=1
node slice grouped -> slice2   i32=0 i32=1 i32=2 i32=3 i32=4 i32=0 i32=2 i32=0 i32=0 i32=0 i32=512 i32=3 i32=1 i32=0 i32=0 i32=1 i32=1 i32=1 i32=1 i32=1
node reshape slice2 -> flat2
node gemm flat2,wo_a_g2 -> proj2   u8=0 u8=1
node slice grouped -> slice3   i32=0 i32=1 i32=2 i32=3 i32=4 i32=0 i32=3 i32=0 i32=0 i32=0 i32=512 i32=4 i32=1 i32=0 i32=0 i32=1 i32=1 i32=1 i32=1 i32=1
node reshape slice3 -> flat3
node gemm flat3,wo_a_g3 -> proj3   u8=0 u8=1
node slice grouped -> slice4   i32=0 i32=1 i32=2 i32=3 i32=4 i32=0 i32=4 i32=0 i32=0 i32=0 i32=512 i32=5 i32=1 i32=0 i32=0 i32=1 i32=1 i32=1 i32=1 i32=1
node reshape slice4 -> flat4
node gemm flat4,wo_a_g4 -> proj4   u8=0 u8=1
node slice grouped -> slice5   i32=0 i32=1 i32=2 i32=3 i32=4 i32=0 i32=5 i32=0 i32=0 i32=0 i32=512 i32=6 i32=1 i32=0 i32=0 i32=1 i32=1 i32=1 i32=1 i32=1
node reshape slice5 -> flat5
node gemm flat5,wo_a_g5 -> proj5   u8=0 u8=1
node slice grouped -> slice6   i32=0 i32=1 i32=2 i32=3 i32=4 i32=0 i32=6 i32=0 i32=0 i32=0 i32=512 i32=7 i32=1 i32=0 i32=0 i32=1 i32=1 i32=1 i32=1 i32=1
node reshape slice6 -> flat6
node gemm flat6,wo_a_g6 -> proj6   u8=0 u8=1
node slice grouped -> slice7   i32=0 i32=1 i32=2 i32=3 i32=4 i32=0 i32=7 i32=0 i32=0 i32=0 i32=512 i32=8 i32=1 i32=0 i32=0 i32=1 i32=1 i32=1 i32=1 i32=1
node reshape slice7 -> flat7
node gemm flat7,wo_a_g7 -> proj7   u8=0 u8=1
node concat proj0,proj1 -> cat1
node concat cat1,proj2 -> cat2
node concat cat2,proj3 -> cat3
node concat cat3,proj4 -> cat4
node concat cat4,proj5 -> cat5
node concat cat5,proj6 -> cat6
node concat cat6,proj7 -> flat
node gemm flat,wo_b -> out   u8=0 u8=1
tensor wo_a_g0 1024x512 bf16 43
node slice weights.wo_a -> wo_a_g0  i32=0 i32=1 i32=2 i32=3 i32=4 i32=0 i32=0 i32=0 i32=0 i32=0 i32=512 i32=1024 i32=0 i32=0 i32=0 i32=1 i32=1 i32=1 i32=1 i32=1
tensor wo_a_g1 1024x512 bf16 44
node slice weights.wo_a -> wo_a_g1  i32=0 i32=1 i32=2 i32=3 i32=4 i32=0 i32=1024 i32=0 i32=0 i32=0 i32=512 i32=2048 i32=0 i32=0 i32=0 i32=1 i32=1 i32=1 i32=1 i32=1
tensor wo_a_g2 1024x512 bf16 45
node slice weights.wo_a -> wo_a_g2  i32=0 i32=1 i32=2 i32=3 i32=4 i32=0 i32=2048 i32=0 i32=0 i32=0 i32=512 i32=3072 i32=0 i32=0 i32=0 i32=1 i32=1 i32=1 i32=1 i32=1
tensor wo_a_g3 1024x512 bf16 46
node slice weights.wo_a -> wo_a_g3  i32=0 i32=1 i32=2 i32=3 i32=4 i32=0 i32=3072 i32=0 i32=0 i32=0 i32=512 i32=4096 i32=0 i32=0 i32=0 i32=1 i32=1 i32=1 i32=1 i32=1
tensor wo_a_g4 1024x512 bf16 47
node slice weights.wo_a -> wo_a_g4  i32=0 i32=1 i32=2 i32=3 i32=4 i32=0 i32=4096 i32=0 i32=0 i32=0 i32=512 i32=5120 i32=0 i32=0 i32=0 i32=1 i32=1 i32=1 i32=1 i32=1
tensor wo_a_g5 1024x512 bf16 48
node slice weights.wo_a -> wo_a_g5  i32=0 i32=1 i32=2 i32=3 i32=4 i32=0 i32=5120 i32=0 i32=0 i32=0 i32=512 i32=6144 i32=0 i32=0 i32=0 i32=1 i32=1 i32=1 i32=1 i32=1
tensor wo_a_g6 1024x512 bf16 49
node slice weights.wo_a -> wo_a_g6  i32=0 i32=1 i32=2 i32=3 i32=4 i32=0 i32=6144 i32=0 i32=0 i32=0 i32=512 i32=7168 i32=0 i32=0 i32=0 i32=1 i32=1 i32=1 i32=1 i32=1
tensor wo_a_g7 1024x512 bf16 50
node slice weights.wo_a -> wo_a_g7  i32=0 i32=1 i32=2 i32=3 i32=4 i32=0 i32=7168 i32=0 i32=0 i32=0 i32=512 i32=8192 i32=0 i32=0 i32=0 i32=1 i32=1 i32=1 i32=1 i32=1
