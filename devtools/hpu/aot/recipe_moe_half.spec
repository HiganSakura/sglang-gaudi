# The MoE half of a decoder layer as one graph, at C1 decode dims.
#
#   hidden_states  the normed activation, from post_attention_layernorm
#   expert_ids, router_weights  from _ordered_routing (torch)
#   ... expert, with ids <- topk, act <- xn, router <- routed
#
# The expert is composite_expert_full.spec; this prepends the two ops that feed
# it. tokens is 1 rather than the 6 the expert was verified at, because the
# router returns six experts for one token and the expert's ids must be
# tokens*experts -- which is 6 here. That is also the served C1 shape.
#
# The expert's packed weights live on the MoE's quant method, cached as
# _hpu_moe_weights (moe.py). scores/text/image/mask are the router's inputs
# and lut is the fp4 table: inputs the seam supplies, not parameters.
#
# The router's output is reshaped to (tokens, experts, 1) before the
# multiply, exactly as the operator does -- without it the multiply sees a
# rank-2 (6,1) against a rank-3 product and the graph will not compile.
#
# The router's `scores` are an input: they are a projection of the hidden state
# through the router weights, which the model computes outside these ops.
#
# The dequant is mxfp4_prepared_dequant_bf16, not the k128 variant: the
# model's MoE glue (hpu_dsv41_expert_n256_pt2.cpp) calls
# decode_guid(normal), which is kDecode =
# custom_deepseek_v41_mxfp4_prepared_dequant_bf16_gaudi2 for the bf16,
# non-k128 path that mxfp4_prepared_moe_bf16_gaudi2 selects. Both ops
# exist and both accept these shapes, so nothing but the name says
# which one this graph is.
#
# w_norm is the MoE norm's weight. scores/text/image/mask are the
# router's inputs and lut is the fp4 table: the seam supplies them.
# The expert's packed weights are layer-relative paths onto the quant
# method's cached _hpu_moe_weights, so the seam can bind them.
#
# tokens=1, experts=6, intermediate=2304, hidden=5120.
#
# `intermediate` is 2304 -- moe_intermediate_size in the config, and the row
# count of the checkpoint's w1 and w3. It was 1152, half, because the value
# came from the glue's `intermediate = stack.at(4).size(2) / 64` arithmetic
# rather than from the checkpoint. Half the fused width is not a rounding
# difference; it is a different operator.
# Shapes are TORCH order; the generator reverses them.

# The MoE has no norm of its own: post_attention_layernorm is the layer's
# and is already in the layer recipe. It has no router either --
# _ordered_routing(topk_ids, topk_weights) is torch, so the ids and
# weights arrive as inputs alongside the normed activation.
#
# An earlier version opened with ffn_norm_quant and router_top6. Both
# are real published kernels and neither is in the set the HPU backend
# binds, so both were a graph the model does not build.
tensor hidden_states 1x5120 bf16 4
tensor expert_ids 1x6 i32 5
tensor router_weights 1x6 f32 6
tensor experts.quant_method._hpu_moe_weights.prepared.q13 6x36x163840 i16 7
tensor experts.quant_method._hpu_moe_weights.prepared.s13 6x36x20480 bf16 8
tensor lut 128 bf16 9
tensor experts.quant_method._hpu_moe_weights.prepared.q2 6x40x73728 i16 10
tensor experts.quant_method._hpu_moe_weights.prepared.s2 6x40x9216 bf16 11
tensor decoded13 6x5120x4608 bf16 12
tensor raw 6x1x4608 bf16 13
tensor first 1x6x4608 bf16 14
tensor gate 1x6x2304 bf16 15
tensor up 1x6x2304 bf16 16
tensor gateF32 1x6x2304 f32 17
tensor upF32 1x6x2304 f32 18
tensor cGate 1x6x2304 f32 19
tensor cUp 1x6x2304 f32 20
tensor silu 1x6x2304 f32 21
tensor product 1x6x2304 f32 22
tensor weighted 1x6x2304 f32 23
tensor routed3 1x6x1 f32 24
tensor rounded 1x6x2304 bf16 25
tensor flat 1x13824 bf16 26
tensor round_out 1x13824 bf16 27
tensor middle 1x6x2304 bf16 28
tensor decoded2 6x2304x5120 bf16 29
tensor act2 6x1x2304 bf16 30
tensor downRaw 6x1x5120 bf16 31
tensor down 1x6x5120 bf16 32
tensor downF32 1x6x5120 f32 33
tensor acc0 1x1x5120 f32 34
tensor row1 1x1x5120 f32 35
tensor sum1 1x1x5120 f32 36
tensor row2 1x1x5120 f32 37
tensor sum2 1x1x5120 f32 38
tensor row3 1x1x5120 f32 39
tensor sum3 1x1x5120 f32 40
tensor row4 1x1x5120 f32 41
tensor sum4 1x1x5120 f32 42
tensor row5 1x1x5120 f32 43
tensor sum5 1x1x5120 f32 44

node custom_deepseek_v41_mxfp4_prepared_dequant_bf16_gaudi2 expert_ids,experts.quant_method._hpu_moe_weights.prepared.q13,experts.quant_method._hpu_moe_weights.prepared.s13,lut -> decoded13
node batch_gemm      hidden_states,decoded13 -> raw      u8=0 u8=0
node reshape         raw          -> first
node slice           first        -> gate     i32=0 i32=1 i32=2 i32=3 i32=4 i32=0 i32=0 i32=0 i32=0 i32=0 i32=2304 i32=6 i32=1 i32=0 i32=0 i32=1 i32=1 i32=1 i32=1 i32=1
node slice           first        -> up       i32=0 i32=1 i32=2 i32=3 i32=4 i32=2304 i32=0 i32=0 i32=0 i32=0 i32=2304 i32=6 i32=1 i32=0 i32=0 i32=1 i32=1 i32=1 i32=1 i32=1
node cast_bf16_to_f32 gate        -> gateF32
node cast_bf16_to_f32 up          -> upF32
node clamp_pt_fwd_f32 gateF32     -> cGate    f32=10 f32=-3.4e38
node clamp_pt_fwd_f32 upF32       -> cUp      f32=10 f32=-10
node silu_fwd_f32     cGate       -> silu
node mult_fwd_f32     silu,cUp    -> product
node reshape         router_weights -> routed3
node mult_fwd_f32     product,routed3 -> weighted
node cast_f32_to_bf16 weighted    -> rounded
node reshape         rounded      -> flat
node custom_deepseek_v41_bf16_identity_gaudi2 flat -> round_out
node reshape         round_out    -> middle
node custom_deepseek_v41_mxfp4_prepared_dequant_bf16_gaudi2 expert_ids,experts.quant_method._hpu_moe_weights.prepared.q2,experts.quant_method._hpu_moe_weights.prepared.s2,lut -> decoded2
node reshape         middle       -> act2
node batch_gemm      act2,decoded2 -> downRaw  u8=0 u8=0
node reshape         downRaw      -> down
node cast_bf16_to_f32 down        -> downF32
node slice           downF32      -> acc0     i32=0 i32=1 i32=2 i32=3 i32=4 i32=0 i32=0 i32=0 i32=0 i32=0 i32=5120 i32=1 i32=1 i32=0 i32=0 i32=1 i32=1 i32=1 i32=1 i32=1
node slice           downF32      -> row1     i32=0 i32=1 i32=2 i32=3 i32=4 i32=0 i32=1 i32=0 i32=0 i32=0 i32=5120 i32=2 i32=1 i32=0 i32=0 i32=1 i32=1 i32=1 i32=1 i32=1
node add_fwd_f32     acc0,row1 -> sum1
node slice           downF32      -> row2     i32=0 i32=1 i32=2 i32=3 i32=4 i32=0 i32=2 i32=0 i32=0 i32=0 i32=5120 i32=3 i32=1 i32=0 i32=0 i32=1 i32=1 i32=1 i32=1 i32=1
node add_fwd_f32     sum1,row2 -> sum2
node slice           downF32      -> row3     i32=0 i32=1 i32=2 i32=3 i32=4 i32=0 i32=3 i32=0 i32=0 i32=0 i32=5120 i32=4 i32=1 i32=0 i32=0 i32=1 i32=1 i32=1 i32=1 i32=1
node add_fwd_f32     sum2,row3 -> sum3
node slice           downF32      -> row4     i32=0 i32=1 i32=2 i32=3 i32=4 i32=0 i32=4 i32=0 i32=0 i32=0 i32=5120 i32=5 i32=1 i32=0 i32=0 i32=1 i32=1 i32=1 i32=1 i32=1
node add_fwd_f32     sum3,row4 -> sum4
node slice           downF32      -> row5     i32=0 i32=1 i32=2 i32=3 i32=4 i32=0 i32=5 i32=0 i32=0 i32=0 i32=5120 i32=6 i32=1 i32=0 i32=0 i32=1 i32=1 i32=1 i32=1 i32=1
node add_fwd_f32     sum4,row5 -> sum5
