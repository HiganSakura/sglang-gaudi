# One expert's W13 and SwiGLU, end to end, from hpu_dsv41_mxfp4_mme_pt2.cpp's
# PreparedV41::AddNode and its linear() helper, tiled_ branch.
#
#   decoded = k128_dequant(ids, q13, s13, lut)      -> (tokens*experts, k, n)
#   act     = view(input, {1, 1, k})                 -- broadcast, tokens > 1
#   raw     = batch_gemm(act, decoded)               -> (tokens*experts, 1, n)
#   first   = view(raw, {tokens, experts, n})        -- ReshapeHelper, no compute
#   gate    = slice(first, axis 0, [0, intermediate))
#   up      = slice(first, axis 0, [intermediate, 2*intermediate))
#   ... cast, clamp, silu, mult, mult router, cast   -- the SwiGLU chain
#
# ReshapeHelper is not a node in the operator source, but a declaration cannot
# alias two tensors to one section: the compiler requires every consumed
# tensor to have a producer, and a same-section tensor with no producing node
# fails with the generic 26. The `reshape` built-in does exist and compiles,
# so the view is expressed as a real node.
#
# tokens=6, experts=6, k=5120, n=2304, intermediate=1152.
#
# Shapes are TORCH order; the generator reverses them. slice takes
# synSliceParams (axes, starts, ends, steps -- 5 unsigned each), and its `ends`
# are `[width, experts, tokens]`, i.e. Synapse order.

tensor ids   1x36              i32   4
tensor q13   36x18x163840      i16   5
tensor s13   36x18x20480       bf16  6
tensor lut   128               bf16  7
tensor act   1x1x5120          bf16  8
tensor decoded13 36x5120x2304  bf16  9

tensor raw   36x1x2304         bf16  20
tensor first 6x6x2304          bf16  22

tensor gate    6x6x1152  bf16  10
tensor up      6x6x1152  bf16  11
tensor gateF32 6x6x1152  f32   12
tensor upF32   6x6x1152  f32   13
tensor cGate   6x6x1152  f32   14
tensor cUp     6x6x1152  f32   15
tensor silu    6x6x1152  f32   16
tensor product 6x6x1152  f32   17
tensor router  6x6x1    f32   21
tensor weighted 6x6x1152 f32   18
tensor rounded 6x6x1152  bf16  19

node custom_deepseek_v41_mxfp4_k128_dequant_bf16_gaudi2  ids,q13,s13,lut -> decoded13
node batch_gemm        act,decoded13 -> raw          u8=0 u8=0
node reshape           raw           -> first
node slice             first         -> gate         i32=0 i32=1 i32=2 i32=3 i32=4 i32=0 i32=0 i32=0 i32=0 i32=0 i32=1152 i32=6 i32=6 i32=0 i32=0 i32=1 i32=1 i32=1 i32=1 i32=1
node slice             first         -> up           i32=0 i32=1 i32=2 i32=3 i32=4 i32=1152 i32=0 i32=0 i32=0 i32=0 i32=2304 i32=6 i32=6 i32=0 i32=0 i32=1 i32=1 i32=1 i32=1 i32=1
node cast_bf16_to_f32  gate          -> gateF32
node cast_bf16_to_f32  up            -> upF32
node clamp_pt_fwd_f32  gateF32       -> cGate      f32=10 f32=-3.4e38
node clamp_pt_fwd_f32  upF32         -> cUp        f32=10 f32=-10
node silu_fwd_f32      cGate         -> silu
node mult_fwd_f32      silu,cUp      -> product
node mult_fwd_f32      product,router -> weighted
node cast_f32_to_bf16  weighted      -> rounded
