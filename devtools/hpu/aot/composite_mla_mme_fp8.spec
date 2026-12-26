# custom_deepseek_v41_mla_mme_gaudi2 -- the main attention, fp8 PV path.
#
# From hpu_dsv41_mla_mme_pt2.cpp's Mla::AddNode with bf16_ == false, which is
# the instantiation ops.mla calls (m.impl("..._mla_mme_gaudi2", run<false>)).
# The bf16_ == true path is composite_mla_full.spec; this is its sibling, and
# the two differ in three of the five nodes:
#
#   kv0,kv1,kv2 = mla_gather(in1,in2,in3,in6,in7,in8)   (bf16, f32, f32)
#   logits      = gemm(q, kv0)          synGEMMParams{false,true}
#   probs       = mla_softmax(logits, kv2, sink, scale)
#   product     = gemm(probs, kv1)      synGEMMParams{false,false}
#   out         = cast_f32_to_bf16(product)
#
# against the bf16 path's mla_shared_kv / mla_exp_bf16 / mla_normalize_bf16.
# So the main attention is five nodes, and the 19 the composition extractor
# counted for this file span both paths plus the selected-prefix and WOA
# variants.
#
# mla_gather is the non-selected-prefix variant, so its mask output is at index
# 2 and it takes three int params: p[0] >= 0 and a multiple of 512 with
# p[0] + 512 <= in0's second extent, p[1] >= 0 within in1, and p[2] in
# {256, 512}. width is 128 here, heads 64.
#
# Shapes are TORCH order; the generator reverses them into Synapse order.

tensor q       64x512   bf16  4
tensor kv_in0  512x512  bf16  5
tensor kv_in1  512x512  bf16  6
tensor indices 1x128    i32   7
tensor one     1        i32   8
tensor pos0    1        i32   9
tensor pos1    1        i32   10
tensor sink    64       f32   11
tensor scale   1        f32   12

tensor kv0     128x512  bf16  13
tensor kv1     128x512  f32   14
tensor kv2     128      f32   15
tensor logits  64x128   f32   16
tensor probs   64x128   f32   17
tensor product 64x512   f32   18
tensor out     64x512   bf16  19

node custom_deepseek_v41_mla_gather_gaudi2   kv_in0,kv_in1,indices,one,pos0,pos1 -> kv0,kv1,kv2 i32=0 i32=0 i32=256
node gemm                                    q,kv0            -> logits   u8=0 u8=1
node custom_deepseek_v41_mla_softmax_gaudi2  logits,kv2,sink,scale -> probs
node gemm                                    probs,kv1        -> product  u8=0 u8=0
node cast_f32_to_bf16                        product          -> out
