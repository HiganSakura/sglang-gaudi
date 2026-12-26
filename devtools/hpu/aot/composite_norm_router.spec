# The two single-kernel composites that join a decoder layer's halves: the FFN
# norm/quant that feeds the experts, and the router that selects them.
#
#   xn, xq, xs = ffn_norm_quant(x, weight)     -- norm, bf16 + fp8 + scale
#   topk, w    = router_top6(scores, text, image, mask)
#
# From hpu_dsv41_ffn_norm_quant_pt2.cpp and hpu_dsv41_router_top6_pt2.cpp.
# Both are one custom node each; they are declared together because between
# them they are the only things standing between the attention block and the
# expert.
#
# ffn_norm_quant takes Params{epsilon, 1/5120} -- two floats, the second a
# fixed value the glue compares -- and returns the normalized bf16, its fp8
# quantization and that quantization's scale.
#
# The router's `mask` is the trap: torch declares it bool, but the glue wants
# DATA_I8, and TensorDataType has no boolean at all. Declaring it u8, which is
# the obvious reading of "one byte", is rejected with
# GLUE_INCOMPATIBLE_INPUT_SIZE.
#
# Shapes are TORCH order; the generator reverses them.

tensor x      1x5120   bf16  4
tensor wnorm  5120     bf16  5
tensor xn     1x5120   bf16  6
tensor xq     1x5120   fp8   7
tensor xs     1x1      f32   8

tensor scores 1x384    f32   9
tensor text   384      f32   10
tensor image  384      f32   11
tensor mask   1        i8    12
tensor topk   1x6      i32   13
tensor routed 1x6      f32   14

node custom_deepseek_v41_ffn_norm_quant_gaudi2 x,wnorm -> xn,xq,xs f32=1e-20 f32=0.0001953125
node custom_deepseek_v41_router_top6_gaudi2   scores,text,image,mask -> topk,routed
