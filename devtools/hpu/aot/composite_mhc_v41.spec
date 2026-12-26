# The DeepSeek-V4.1 mHC residual machinery, with the kernels that actually fit
# this model.
#
#   ro, co, rms = v41_mhc_post_prepare(x, r, p, c, n)
#   g           = mhc_gates_f32(projection, rms, scale, base)
#
# This replaces composite_mhc_post_pre.spec, which used
# custom_deepseek_v4_mhc_post_prepare_gaudi2. That kernel compiles, runs, and
# has a hard-coded kHiddenSize of 4096 -- it is the DeepSeek-V4 (not -1)
# variant. V4.1-Flash's config says hc_mult=4 and hidden_size=5120, so the
# 4096 kernel cannot be the one the model uses, and nothing in the toolchain
# says so: the declaration compiled and launched happily.
#
# The v41 op checks maxSizes[0] == 5120 directly, and takes five inputs and
# returns three tensors. Verified: GLUE_SUCCESS, elf 33620.
#
# Note this is named `prefill_` in the library. It is the only V4.1-sized mHC
# post/pre kernel published, and the decode path has no other candidate, so
# either it serves both or the decode path has no AOT mHC -- which is worth
# settling rather than assuming.
#
# tokens = 1. Shapes are TORCH order; the generator reverses them, and the
# glue's checks are all in Synapse order.

tensor x          1x5120    bf16  4
tensor r          1x4x5120  bf16  5
tensor p          1x4       f32   6
tensor c          1x4x4     f32   7
tensor n          1x4       f32   8
tensor ro         1x4x5120  bf16  9
tensor co         1x5120    bf16  10
tensor rms        1x1       f32   11
tensor projection 1x24      f32   12
tensor scale      3         f32   13
tensor base       24        f32   14
tensor g          1x24      f32   15

node custom_deepseek_v41_prefill_mhc_post_prepare_gaudi2 x,r,p,c,n -> ro,co,rms
node custom_deepseek_v41_mhc_gates_f32_gaudi2 projection,rms,scale,base -> g
