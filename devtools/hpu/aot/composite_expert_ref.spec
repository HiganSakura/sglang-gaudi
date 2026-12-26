# The expert's W13 -> SwiGLU -> W2 -> accumulate chain with the two decoded
# weight matrices supplied as INPUTS rather than produced by the fp4 dequant.
#
# The dequant's fp4 semantics -- how i16 packs two fp4 values, how the
# 128-entry lookup maps them, how the bf16 scale applies -- are not documented
# in the sources read so far, so it cannot be restated independently. Everything
# downstream of it can be, and that is where a wiring mistake would be
# invisible: the batch_gemm operand order, the reshape views, the slice ranges,
# the SwiGLU, the second batch_gemm and the accumulation over experts.
#
# Dims are as small as the kernels allow. tokens=2, experts=2,
# intermediate=32, hidden=32. They are not smaller because the
# bf16_identity node requires tokens*experts*intermediate to be a multiple of
# kVectorWidth = 128.
#
# Shapes are TORCH order; the generator reverses them.

tensor act        1x1x32                 bf16 4
tensor decoded13  4x32x64                bf16 5
tensor router     2x2x1                  f32  6
tensor decoded2   4x32x32                bf16 7
tensor raw        4x1x64                 bf16 8
tensor first      2x2x64                 bf16 9
tensor gate       2x2x32                 bf16 10
tensor up         2x2x32                 bf16 11
tensor gateF32    2x2x32                 f32  12
tensor upF32      2x2x32                 f32  13
tensor cGate      2x2x32                 f32  14
tensor cUp        2x2x32                 f32  15
tensor silu       2x2x32                 f32  16
tensor product    2x2x32                 f32  17
tensor weighted   2x2x32                 f32  18
tensor rounded    2x2x32                 bf16 19
tensor flat       1x128                  bf16 20
tensor round_out  1x128                  bf16 21
tensor middle     2x2x32                 bf16 22
tensor act2       4x1x32                 bf16 23
tensor downRaw    4x1x32                 bf16 24
tensor down       2x2x32                 bf16 25
tensor downF32    2x2x32                 f32  26
tensor acc0       2x1x32                 f32  27
tensor row1       2x1x32                 f32  28
tensor acc1       2x1x32                 f32  29

node batch_gemm       act,decoded13 -> raw      u8=0 u8=0
node reshape          raw          -> first
node slice            first        -> gate     i32=0 i32=1 i32=2 i32=3 i32=4 i32=0 i32=0 i32=0 i32=0 i32=0 i32=32 i32=2 i32=2 i32=0 i32=0 i32=1 i32=1 i32=1 i32=1 i32=1
node slice            first        -> up       i32=0 i32=1 i32=2 i32=3 i32=4 i32=32 i32=0 i32=0 i32=0 i32=0 i32=64 i32=2 i32=2 i32=0 i32=0 i32=1 i32=1 i32=1 i32=1 i32=1
node cast_bf16_to_f32 gate         -> gateF32
node cast_bf16_to_f32 up           -> upF32
node clamp_pt_fwd_f32 gateF32      -> cGate    f32=10 f32=-3.4e38
node clamp_pt_fwd_f32 upF32        -> cUp      f32=10 f32=-10
node silu_fwd_f32     cGate        -> silu
node mult_fwd_f32     silu,cUp     -> product
node mult_fwd_f32     product,router -> weighted
node cast_f32_to_bf16 weighted     -> rounded
node reshape          rounded      -> flat
node custom_deepseek_v41_bf16_identity_gaudi2 flat -> round_out
node reshape          round_out    -> middle
node reshape          middle       -> act2
node batch_gemm       act2,decoded2 -> downRaw  u8=0 u8=0
node reshape          downRaw      -> down
node cast_bf16_to_f32 down         -> downF32
node slice            downF32      -> acc0     i32=0 i32=1 i32=2 i32=3 i32=4 i32=0 i32=0 i32=0 i32=0 i32=0 i32=32 i32=1 i32=2 i32=0 i32=0 i32=1 i32=1 i32=1 i32=1 i32=1
node slice            downF32      -> row1     i32=0 i32=1 i32=2 i32=3 i32=4 i32=0 i32=1 i32=0 i32=0 i32=0 i32=32 i32=2 i32=2 i32=0 i32=0 i32=1 i32=1 i32=1 i32=1 i32=1
node add_fwd_f32      acc0,row1    -> acc1
