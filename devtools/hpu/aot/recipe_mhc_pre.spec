# The mHC pre chain, C1 decode, from dsv4/math.py::hc_pre.
#
#   control                 = control_gemv_rrms_bf16(flat, packed_fn)
#   projection, rrms        = control[:, :24], control[:, 24:]
#   gates                   = mhc_gates_f32(projection, rrms, scale, base)
#   comb                    = gates[:, 8:24]
#   comb                    = sinkhorn4(comb)
#
# The layer calls this with previous_pre=None and packed_fn=hc_fn, so the
# packed branch of the control projection is the one taken -- not
# control_gemv_f32, which requires packed_fn to be None. That is worth stating
# because the two branches produce the same shape and only one is on the path.
#
# Three details the probes settled rather than the shapes suggesting them:
#
#   * control_gemv_rrms_bf16 takes TWO floats -- eps and a fixed 1/20480 that
#     the glue compares with != -- so one float returns GLUE_FAILED.
#   * its weight is F32 while its activation is BF16. Passing both as bf16
#     returns GLUE_INCOMPATIBLE_DATA_TYPE.
#   * its output is (T, 25): 24 projection columns and one rrms.
#
# sinkhorn4 wants rank 2, maxSizes[1] == 1, and maxSizes[0] a multiple of 16.
# The model hands it comb as (T, 4, 4); (1, 16) is the same memory and is the
# rank it accepts.
#
# NOT here: the collapse. `previous_pre` is None so it becomes `pre`, and the
# reduction is `(residual.float() * pre.unsqueeze(-1)).sum(1)` -- torch, with a
# sum over an axis, which is not in this directory's verified vocabulary.
# 20480 is copies * hidden = 4 * 5120.
#
# Shapes are TORCH order; the generator reverses them.

tensor flat       1x20480  bf16  4
tensor packed_fn  24x20480 f32   5
tensor scale      3        f32   6
tensor base       24       f32   7

tensor control    1x25     f32   8
tensor projection 1x24     f32   9
tensor rrms       1x1      f32   10
tensor gates      1x24     f32   11
tensor comb16     1x16     f32   12
tensor comb_out   1x16     f32   13

node custom_deepseek_v41_control_gemv_rrms_bf16_gaudi2 flat,packed_fn -> control f32=1e-20 f32=4.8828125e-05
node slice control -> projection  i32=0 i32=1 i32=2 i32=3 i32=4 i32=0 i32=0 i32=0 i32=0 i32=0 i32=24 i32=1 i32=0 i32=0 i32=0 i32=1 i32=1 i32=1 i32=1 i32=1
node slice control -> rrms        i32=0 i32=1 i32=2 i32=3 i32=4 i32=24 i32=0 i32=0 i32=0 i32=0 i32=25 i32=1 i32=0 i32=0 i32=0 i32=1 i32=1 i32=1 i32=1 i32=1
node custom_deepseek_v41_mhc_gates_f32_gaudi2 projection,rrms,scale,base -> gates
node slice gates -> comb16        i32=0 i32=1 i32=2 i32=3 i32=4 i32=8 i32=0 i32=0 i32=0 i32=0 i32=24 i32=1 i32=0 i32=0 i32=0 i32=1 i32=1 i32=1 i32=1 i32=1
node custom_deepseek_v4_sinkhorn4_gaudi2 comb16 -> comb_out
