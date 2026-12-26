# hc_post and the mHC collapse, expressed from arithmetic and a ones-gemm.
#
# hc_post in dsv4/math.py:
#
#   mixed = (comb.unsqueeze(-1) * residual.float().unsqueeze(2)).sum(1)
#   return (value.float().unsqueeze(1) * post.unsqueeze(-1) + mixed).to(value.dtype)
#
# The `sum(1)` is over the copies axis, and `comb[c, c'] * residual[c']` summed
# over c' is a matmul. It needs **transpose_a**: with A given as [M=c, K=c']
# and residual as B[N=hidden, K=c'], batch_gemm gives
# C[n,c] = sum_c' comb[c,c'] * residual[n,c'], which is the model's sum.
#
# The first version of this file asserted the opposite -- that the Synapse dim
# order supplied the mapping with no transpose, reasoning from comb's d0 being
# torch's last axis. It was wrong, and the measured error was 0.67 relative,
# with the transposed reference matching to 4.8e-7. A confident derivation in
# a comment is not evidence, and that one was written in the same voice as the
# verified findings around it.
#
# The collapse is the same trick on the other axis:
#
#   collapsed = (residual.float() * pre.unsqueeze(-1)).sum(1)
#
# is a ones-gemm: A = ones[K=copies, M=1], B = product[N=hidden, K=copies].
#
# `broadcast` covers `unsqueeze`: it takes one input and produces the declared
# output shape. `mult_fwd_f32` broadcasts a leading extent of 1 against the
# full extent, which is what value.unsqueeze(1) * post.unsqueeze(-1) needs.
#
# copies=4, hidden=5120, tokens=1.
#
# Shapes are TORCH order; the generator reverses them.

tensor value     1x5120    bf16  4
tensor post      1x4       bf16  5
tensor comb      1x4x4     f32   6
tensor residual  1x4x5120  bf16  7

tensor value_f32 1x5120    f32   8
tensor value3    1x1x5120  f32   9
tensor value_b   1x4x5120  f32   10
tensor post_f32  1x4       f32   11
tensor post3     1x4x1     f32   12
tensor res_f32   1x4x5120  f32   13
tensor scaled    1x4x5120  f32   14
tensor mixed     1x4x5120  f32   15
tensor summed    1x4x5120  f32   16
tensor post_out  1x4x5120  bf16  17

tensor pre       1x4       f32   18
tensor pre3      1x4x1     f32   19
tensor weighted  1x4x5120  f32   20
tensor ones      1x1x4     f32   21
tensor collapsed_f32 1x1x5120 f32 22
tensor collapsed 1x1x5120 bf16 23

node cast_bf16_to_f32 value    -> value_f32
node reshape          value_f32 -> value3
node broadcast        value3   -> value_b
node cast_bf16_to_f32 post     -> post_f32
node reshape          post_f32 -> post3
node mult_fwd_f32     value_b,post3 -> scaled
node cast_bf16_to_f32 residual -> res_f32
node batch_gemm       comb,res_f32 -> mixed   u8=1 u8=0
node add_fwd_f32      scaled,mixed -> summed
node cast_f32_to_bf16 summed   -> post_out

node reshape          pre      -> pre3
node mult_fwd_f32     res_f32,pre3 -> weighted
node batch_gemm       ones,weighted -> collapsed_f32  u8=0 u8=0
node cast_f32_to_bf16 collapsed_f32 -> collapsed
