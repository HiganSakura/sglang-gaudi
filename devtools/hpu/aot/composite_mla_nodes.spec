# The bf16/bf16-PV MLA decode path's own kernels, as nodes.
#
# Sequence from graph_composition.txt (hpu_dsv41_mla_mme_pt2.cpp, the bf16_
# branch of Mla::AddNode): mla_shared_kv -> gemm -> mla_exp_bf16 -> gemm ->
# mla_normalize_bf16, plus the gemm built-ins between them which cannot be
# declared as standalone nodes here (they need their operands from the chain).
#
# This file declares the three custom kernels of that path with the shapes
# their glue requires, so each is known good before the chain is assembled.
#
# Shapes here are TORCH order and the generator reverses them into Synapse
# order, so the glue's `maxSizes[0] == width` is written `width` last. Getting
# this backwards is silent: a rank-2 tensor simply arrives transposed and the
# compile fails with no explanation. width=128, heads=64.
#
#   mla_shared_kv     6 in (kv, kv, indices, one, pos, pos) -> kv bf16, mask f32
#   mla_exp_bf16      4 in (logits, mask, sink, scale)      -> probs bf16, inv f32
#   mla_normalize     2 in (product, inverse)               -> out bf16

tensor kv0      512x512  bf16  4
tensor kv1      512x512  bf16  5
tensor indices  1x128    i32   6
tensor one      1        i32   7
tensor pos0     1        i32   8
tensor pos1     1        i32   9
tensor kv_out   128x512  bf16  10
tensor mask     128      f32   11

tensor logits   64x128   f32   12
tensor sink     64       f32   13
tensor scale    1        f32   14
tensor probs    64x128   bf16  15
tensor inverse  64x1     f32   16

tensor product  64x512   f32   17
tensor out      64x512   bf16  18

node custom_deepseek_v41_mla_shared_kv_gaudi2  kv0,kv1,indices,one,pos0,pos1 -> kv_out,mask  i32=0 i32=0 i32=256
node custom_deepseek_v41_mla_exp_bf16_gaudi2   logits,mask,sink,scale        -> probs,inverse
node custom_deepseek_v41_mla_normalize_bf16_gaudi2 product,inverse          -> out
