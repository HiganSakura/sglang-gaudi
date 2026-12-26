# The mHC mixer's gates and Sinkhorn, from
# deepseek_v4.py::_hc_mix_stats's fused path:
#
#   gates = mhc_gates_f32(projection, rrms, scale, base)   -- (tokens, 24)
#   pre, post = gates[:, :4], gates[:, 4:8]
#   comb      = gates[:, 8:24].reshape(-1, 4, 4)
#   comb      = sinkhorn4(comb)                            -- normalised
#
# Only the comb branch is declared here; pre and post are slices of the same
# gates tensor and are plain views, so a declaration that has `gates` has
# them.
#
# mhc_gates_f32 folds the pre/post split and the Sinkhorn iterations into one
# operator on the HPU path; sinkhorn4 is kept separate because the model
# reshapes comb to (tokens, 4, 4) first and normalises it there. The two are
# declared together because between them they are the layer's mixer, which is
# what the residual connections run through.
#
# tokens=2, copies=4. Shapes are TORCH order; the generator reverses them, and
# slice's `ends` are [width, tokens] in Synapse order.

tensor projection 2x24  f32  4
tensor rrms       2x1   f32  5
tensor scale      3     f32  6
tensor base       24    f32  7
tensor gates      2x24  f32  8
tensor comb16     2x16  f32  9
tensor comb       1x32  f32  10
tensor comb_out   1x32  f32  11

node custom_deepseek_v41_mhc_gates_f32_gaudi2 projection,rrms,scale,base -> gates
node slice     gates  -> comb16  i32=0 i32=1 i32=2 i32=3 i32=4 i32=8 i32=0 i32=0 i32=0 i32=0 i32=24 i32=2 i32=0 i32=0 i32=0 i32=1 i32=1 i32=1 i32=1 i32=1
node reshape   comb16 -> comb
node custom_deepseek_v4_sinkhorn4_gaudi2 comb -> comb_out
