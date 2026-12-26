# custom_deepseek_v41_q_norm_projection_rope_gaudi2, the fused-norm decode path.
#
# Node sequence from graph_composition.txt
# (hpu_dsv41_q_projection_rope_pt2.cpp, AddNode, fused_norm_ == true); shapes
# from that file's norm_meta and from the kernels' own checks in
# kernel_contracts.txt. Torch shapes, one decode row.
#
#   qnorm_quant(x, norm)            -> q (fp8), qs (f32 scale)
#   gemm(q, w)                      -> product (f32)
#   q_scale_rope(product, channel, qs, pos, table) -> out (bf16)
#
# eps is the model's rms_norm_eps and the second norm param is the fixed
# 1/1280 the glue compares; gemm's params are synGEMMParams{false, true}.

tensor x       1x1280     bf16  4
tensor norm    1280       bf16  5
tensor w       1280x16384 fp8   6
tensor channel 1x16384    f32   7
tensor pos     1          i32   8
tensor table   512x64     f32   9
tensor q       1x1280     fp8   10
tensor qs      1x1        f32   11
tensor product 1x16384    f32   12
tensor out     1x16384    bf16  13

node custom_deepseek_v41_qnorm_quant_gaudi2   x,norm         -> q,qs     f32=1e-20 f32=0.00078125
node gemm                                     q,w            -> product
node custom_deepseek_v41_q_scale_rope_gaudi2  product,channel,qs,pos,table -> out
