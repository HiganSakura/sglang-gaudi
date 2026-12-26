# The complete bf16 MLA decode path, as in hpu_dsv41_mla_mme_pt2.cpp's bf16_
# branch of Mla::AddNode.
#
#   q    = Reshape(syn_in(0), {heads,512})           -- q is declared directly
#   kv   = mla_shared_kv(syn_in(1..3), syn_in(6..8))  -> kv0 bf16, kv1 f32
#   logits = gemm(q, kv0)        synGEMMParams{false,true}
#   probs  = mla_exp_bf16(logits, kv1, syn_in(4), syn_in(5))
#                                                    -> probs0 bf16, probs1 f32
#   product= gemm(probs0, kv0)   synGEMMParams{false,false}
#   out    = mla_normalize_bf16(product, probs1)
#
# ReshapeHelper is only a symbol in the compiled plugin -- no header -- but it
# reinterprets a tensor's geometry rather than computing anything, and syn_in(0)
# is an input this declaration owns, so q is simply declared with the shape the
# gemm needs.
#
# Shapes are TORCH order; the generator reverses them into Synapse order, which
# is what the glue checks. So gemm's A[K,M] is written MxK and B is written to
# match the transpose_b flag: with {false,true} it is [K,N] -> NxK here, and
# with {false,false} it is [N,K] -> KxN here. heads=64, width=128.

tensor q        64x512   bf16  4
tensor kv_in0   512x512  bf16  5
tensor kv_in1   512x512  bf16  6
tensor indices  1x128    i32   7
tensor one      1        i32   8
tensor pos0     1        i32   9
tensor pos1     1        i32   10
tensor sink     64       f32   11
tensor scale    1        f32   12

tensor kv0      128x512  bf16  13
tensor kv1      128      f32   14
tensor logits   64x128   f32   15
tensor probs0   64x128   bf16  16
tensor probs1   64x1     f32   17
tensor product  64x512   f32   18
tensor out      64x512   bf16  19

node custom_deepseek_v41_mla_shared_kv_gaudi2      kv_in0,kv_in1,indices,one,pos0,pos1 -> kv0,kv1   i32=0 i32=0 i32=256
node gemm                                          q,kv0                -> logits    u8=0 u8=1
node custom_deepseek_v41_mla_exp_bf16_gaudi2       logits,kv1,sink,scale -> probs0,probs1
node gemm                                          probs0,kv0           -> product   u8=0 u8=0
node custom_deepseek_v41_mla_normalize_bf16_gaudi2 product,probs1       -> out
