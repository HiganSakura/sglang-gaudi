# The mHC residual wrapper: hc_pre followed by hc_post, which is the unit a
# decoder layer uses twice -- once around the attention sublayer and once around
# the MoE sublayer.
#
#   y, pre, post, comb = hc_pre(x, fn, scale, base)
#   h_out              = hc_post(value, x, post, comb)
#
# `x` is the residual stream state (T, copies, hidden) and `y` is hc_pre's
# collapse of it, which is what the sublayer normalises and consumes. `value`
# is that sublayer's output, and `h_out` is the new stream state.
#
# hc_pre's custom part is control_gemv_rrms_bf16 -> gates -> sinkhorn4; its
# collapse is a ones-gemm. hc_post is entirely arithmetic and a transposed
# gemm. Neither has a built-in reduction available, which is why the ones-gemm
# is there.
#
# tokens=1, copies=4, hidden=5120.
#
# The ones-gemm yields (T, 1, hidden) because a gemm's output keeps the
# rank of its operands, and the collapse is (T, hidden) -- so a reshape
# sits between them. Casting straight across the rank change does not
# compile.
#
# Shapes are TORCH order.

tensor x              1x4x5120              bf16 4
tensor fn             24x20480              f32  5
tensor scale          3                     f32  6
tensor base           24                    f32  7
tensor value          1x5120                bf16 8
tensor flat           1x20480               bf16 9
tensor control        1x25                  f32  10
tensor projection     1x24                  f32  11
tensor rrms           1x1                   f32  12
tensor gates          1x24                  f32  13
tensor pre            1x4                   f32  14
tensor post           1x4                   f32  15
tensor comb16         1x16                  f32  16
tensor comb_out       1x16                  f32  17
tensor comb           1x4x4                 f32  18
tensor x_f32          1x4x5120              f32  19
tensor pre3           1x4x1                 f32  20
tensor weighted       1x4x5120              f32  21
tensor ones           1x1x4                 f32  22
tensor collapsed_f32  1x1x5120              f32  23
tensor collapsed2    1x5120                f32  60
tensor y              1x5120                bf16 24
tensor value_f32      1x5120                f32  25
tensor value3         1x1x5120              f32  26
tensor value_b        1x4x5120              f32  27
tensor post3          1x4x1                 f32  28
tensor scaled         1x4x5120              f32  29
tensor mixed          1x4x5120              f32  30
tensor summed         1x4x5120              f32  31
tensor h_out          1x4x5120              bf16 32

node reshape          x -> flat
node custom_deepseek_v41_control_gemv_rrms_bf16_gaudi2 flat,fn -> control f32=1e-20 f32=4.8828125e-05
node slice control -> projection i32=0 i32=1 i32=2 i32=3 i32=4 i32=0 i32=0 i32=0 i32=0 i32=0 i32=24 i32=1 i32=0 i32=0 i32=0 i32=1 i32=1 i32=1 i32=1 i32=1
node slice control -> rrms       i32=0 i32=1 i32=2 i32=3 i32=4 i32=24 i32=0 i32=0 i32=0 i32=0 i32=25 i32=1 i32=0 i32=0 i32=0 i32=1 i32=1 i32=1 i32=1 i32=1
node custom_deepseek_v41_mhc_gates_f32_gaudi2 projection,rrms,scale,base -> gates
node slice gates   -> pre        i32=0 i32=1 i32=2 i32=3 i32=4 i32=0 i32=0 i32=0 i32=0 i32=0 i32=4 i32=1 i32=0 i32=0 i32=0 i32=1 i32=1 i32=1 i32=1 i32=1
node slice gates -> post    i32=0 i32=1 i32=2 i32=3 i32=4 i32=4 i32=0 i32=0 i32=0 i32=0 i32=8 i32=1 i32=0 i32=0 i32=0 i32=1 i32=1 i32=1 i32=1 i32=1
node slice gates -> comb16  i32=0 i32=1 i32=2 i32=3 i32=4 i32=8 i32=0 i32=0 i32=0 i32=0 i32=24 i32=1 i32=0 i32=0 i32=0 i32=1 i32=1 i32=1 i32=1 i32=1
node custom_deepseek_v4_sinkhorn4_gaudi2 comb16 -> comb_out
node reshape          comb_out -> comb
node cast_bf16_to_f32 x -> x_f32
node reshape          pre -> pre3
node mult_fwd_f32     x_f32,pre3 -> weighted
node batch_gemm       ones,weighted -> collapsed_f32  u8=0 u8=0
node reshape          collapsed_f32 -> collapsed2
node cast_f32_to_bf16 collapsed2 -> y
node cast_bf16_to_f32 value -> value_f32
node reshape          value_f32 -> value3
node broadcast        value3 -> value_b
node reshape          post -> post3
node mult_fwd_f32     value_b,post3 -> scaled
node batch_gemm       comb,x_f32 -> mixed   u8=1 u8=0
node add_fwd_f32      scaled,mixed -> summed
node cast_f32_to_bf16 summed -> h_out
