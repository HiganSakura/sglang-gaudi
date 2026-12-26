# The MoE expert's SwiGLU and routing, from hpu_dsv41_mxfp4_mme_pt2.cpp's
# PreparedV41::AddNode, moe_ branch.
#
#   gate, up = slice(first)                  -- the W13 gemm's two halves
#   gateF32, upF32 = cast(gate/up, f32)
#   clippedGate = clamp(gateF32, -inf, 10)   -- reference model.py Expert.forward
#   clippedUp   = clamp(upF32,  -10,  10)
#   silu        = silu(clippedGate)
#   product     = silu * clippedUp
#   weighted    = product * router           -- routing applied in FP32
#   out         = cast(weighted, bf16)
#
# The gate/up inputs stand in for the two halves of the W13 dequant+gemm that
# produces them; that part is composite_fp4_dequant.spec plus a gemm, and is
# assembled separately. Everything here is a graph-compiler built-in, so this
# is the first composite that exercises the verified built-in vocabulary rather
# than custom kernels -- which is why the shapes can be small: tokens=2,
# experts=3, intermediate=128.
#
# Shapes are TORCH order; the generator reverses them. clamp takes
# ns_ClampKernel::Params: two f32, lower then upper. -3.4e38 stands in for the
# -infinity the operator uses, so keep it as one value rather than a range.
#
# clamp takes ns_ClampKernel::Params, and its fields are ordered
# UPPER FIRST:
#
#     struct Params { fint_t upperBound; fint_t lowerBound; };
#
# from synapse/specs_external/perf_lib_layer_params.h. The operator source
# sets them by name -- `gateClip.lowerBound.f = -inf; gateClip.upperBound.f
# = 10.0f` -- which says nothing about the layout, so writing them
# lower-then-upper in declaration order is silently wrong. It is not silent
# for long: clamp(0, upper=-3.4e38, lower=10) returns -3.4e38, which is what
# the smoke readback showed as 9ec97fff. Params here are upper, then lower.

tensor gate    2x3x128  bf16  4
tensor up      2x3x128  bf16  5
tensor router  2x3x1    f32   6

tensor gateF32 2x3x128  f32   7
tensor upF32   2x3x128  f32   8
tensor cGate   2x3x128  f32   9
tensor cUp     2x3x128  f32   10
tensor silu    2x3x128  f32   11
tensor product 2x3x128  f32   12
tensor weighted 2x3x128 f32   13
tensor out     2x3x128  bf16  14

node cast_bf16_to_f32  gate                 -> gateF32
node cast_bf16_to_f32  up                   -> upF32
node clamp_pt_fwd_f32  gateF32              -> cGate    f32=10 f32=-3.4e38
node clamp_pt_fwd_f32  upF32                -> cUp      f32=10 f32=-10
node silu_fwd_f32      cGate                -> silu
node mult_fwd_f32      silu,cUp             -> product
node mult_fwd_f32      product,router       -> weighted
node cast_f32_to_bf16  weighted             -> out
