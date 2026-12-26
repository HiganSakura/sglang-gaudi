# One complete DeepSeek-V4.1 expert, W13 and W2, from
# hpu_dsv41_mxfp4_mme_pt2.cpp's PreparedV41::AddNode (moe_ branch) and its
# linear/cast/round/slice helpers, tiled_ path.
#
#   decoded13 = k128_dequant(ids, q13, s13, lut)
#   raw       = batch_gemm(view(act,{1,1,k}), decoded13)
#   first     = view(raw, {tokens, experts, n})
#   gate, up  = slice(first)              -- the two halves of W13
#   ...       cast, clamp, silu, mult, mult(router), cast
#   flat      = view(rounded, {1, tokens*experts*width})
#   round_out = bf16_identity(flat)       -- a boundary, not arithmetic
#   middle    = view(round_out, {tokens, experts, width})
#   decoded2  = k128_dequant(ids, q2, s2, lut)
#   downRaw   = batch_gemm(view(middle,{tokens*experts,1,k}), decoded2)
#   down      = view(downRaw, {tokens, experts, hidden})
#   downF32   = cast(down, f32)
#   out       = sum over experts of slice(downF32, axis 1)
#
# tokens=6, experts=6, intermediate=1152, hidden=5120, k13=5120, k2=1152.
# Shapes are TORCH order; the generator reverses them into Synapse order.
# slice takes synSliceParams with `ends` = [width, experts, tokens].

tensor ids        1x36                 i32  4
tensor q13        36x18x163840         i16  5
tensor s13        36x18x20480          bf16 6
tensor lut        128                  bf16 7
tensor act        1x1x5120             bf16 8
tensor decoded13  36x5120x2304         bf16 9
tensor raw        36x1x2304            bf16 20
tensor first      6x6x2304             bf16 21
tensor gate       6x6x1152             bf16 10
tensor up         6x6x1152             bf16 11
tensor gateF32    6x6x1152             f32  12
tensor upF32      6x6x1152             f32  13
tensor cGate      6x6x1152             f32  14
tensor cUp        6x6x1152             f32  15
tensor silu       6x6x1152             f32  16
tensor product    6x6x1152             f32  17
tensor router     6x6x1                f32  22
tensor weighted   6x6x1152             f32  18
tensor rounded    6x6x1152             bf16 19
tensor flat       1x41472              bf16 23
tensor round_out  1x41472              bf16 24
tensor middle     6x6x1152             bf16 25
tensor q2         36x40x36864          i16  26
tensor s2         36x40x4608           bf16 27
tensor decoded2   36x1152x5120         bf16 28
tensor act2       36x1x1152            bf16 29
tensor downRaw    36x1x5120            bf16 30
tensor down       6x6x5120             bf16 31
tensor downF32    6x6x5120             f32  32
tensor acc0       6x1x5120             f32  33
tensor row1                 6x1x5120            f32   34
tensor sum1                 6x1x5120            f32   41
tensor row2                 6x1x5120            f32   35
tensor sum2                 6x1x5120            f32   42
tensor row3                 6x1x5120            f32   36
tensor sum3                 6x1x5120            f32   43
tensor row4                 6x1x5120            f32   37
tensor sum4                 6x1x5120            f32   44
tensor row5                 6x1x5120            f32   38
tensor sum5                 6x1x5120            f32   45

node custom_deepseek_v41_mxfp4_k128_dequant_bf16_gaudi2 ids,q13,s13,lut -> decoded13
node batch_gemm      act,decoded13 -> raw      u8=0 u8=0
node reshape         raw          -> first
node slice           first        -> gate     i32=0 i32=1 i32=2 i32=3 i32=4 i32=0 i32=0 i32=0 i32=0 i32=0 i32=1152 i32=6 i32=6 i32=0 i32=0 i32=1 i32=1 i32=1 i32=1 i32=1
node slice           first        -> up       i32=0 i32=1 i32=2 i32=3 i32=4 i32=1152 i32=0 i32=0 i32=0 i32=0 i32=2304 i32=6 i32=6 i32=0 i32=0 i32=1 i32=1 i32=1 i32=1 i32=1
node cast_bf16_to_f32 gate        -> gateF32
node cast_bf16_to_f32 up          -> upF32
node clamp_pt_fwd_f32 gateF32     -> cGate    f32=10 f32=-3.4e38
node clamp_pt_fwd_f32 upF32       -> cUp      f32=10 f32=-10
node silu_fwd_f32     cGate       -> silu
node mult_fwd_f32     silu,cUp    -> product
node mult_fwd_f32     product,router -> weighted
node cast_f32_to_bf16 weighted    -> rounded
node reshape         rounded      -> flat
node custom_deepseek_v41_bf16_identity_gaudi2 flat -> round_out
node reshape         round_out    -> middle
node custom_deepseek_v41_mxfp4_k128_dequant_bf16_gaudi2 ids,q2,s2,lut -> decoded2
node reshape         middle       -> act2
node batch_gemm      act2,decoded2 -> downRaw  u8=0 u8=0
node reshape         downRaw      -> down
node cast_bf16_to_f32 down        -> downF32
node slice           downF32      -> acc0     i32=0 i32=1 i32=2 i32=3 i32=4 i32=0 i32=0 i32=0 i32=0 i32=0 i32=5120 i32=1 i32=6 i32=0 i32=0 i32=1 i32=1 i32=1 i32=1 i32=1
node slice           downF32      -> row1     i32=0 i32=1 i32=2 i32=3 i32=4 i32=0 i32=1 i32=0 i32=0 i32=0 i32=5120 i32=2 i32=6 i32=0 i32=0 i32=1 i32=1 i32=1 i32=1 i32=1
node add_fwd_f32     acc0,row1 -> sum1
node slice           downF32      -> row2     i32=0 i32=1 i32=2 i32=3 i32=4 i32=0 i32=2 i32=0 i32=0 i32=0 i32=5120 i32=3 i32=6 i32=0 i32=0 i32=1 i32=1 i32=1 i32=1 i32=1
node add_fwd_f32     sum1,row2 -> sum2
node slice           downF32      -> row3     i32=0 i32=1 i32=2 i32=3 i32=4 i32=0 i32=3 i32=0 i32=0 i32=0 i32=5120 i32=4 i32=6 i32=0 i32=0 i32=1 i32=1 i32=1 i32=1 i32=1
node add_fwd_f32     sum2,row3 -> sum3
node slice           downF32      -> row4     i32=0 i32=1 i32=2 i32=3 i32=4 i32=0 i32=4 i32=0 i32=0 i32=0 i32=5120 i32=5 i32=6 i32=0 i32=0 i32=1 i32=1 i32=1 i32=1 i32=1
node add_fwd_f32     sum3,row4 -> sum4
node slice           downF32      -> row5     i32=0 i32=1 i32=2 i32=3 i32=4 i32=0 i32=5 i32=0 i32=0 i32=0 i32=5120 i32=6 i32=6 i32=0 i32=0 i32=1 i32=1 i32=1 i32=1 i32=1
node add_fwd_f32     sum4,row5 -> sum5
