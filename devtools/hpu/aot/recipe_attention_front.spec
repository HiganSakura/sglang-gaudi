# The front half of the attention block, decode path, from
# attention.py::PagedCSA2Attention.forward and its projections.
#
#   query_input = gemm(hidden_states, wq_a)
#   kv_input    = gemm(hidden_states, wkv)
#   qr          = attention_norm(query_input, q_norm, eps)
#   projected   = gemm(qr, wq_b)
#   query       = rope(projected.view(T, heads, HEAD_DIM), positions, table)
#   kv          = kv_norm_rope(kv_input, kv_norm, positions, table, eps)
#
# **An earlier version of this file used qnorm_quant and q_scale_rope, and the
# model never calls either.** They appear in
# hpu_dsv41_q_projection_rope_pt2.cpp, the vendor's pytorch-side op
# definitions, and nowhere in dsv4/ops.py. The model's own project_query is
#
#     projected = F.linear(value, weight).reshape(-1, self.heads, HEAD_DIM)
#     return self._rope(projected, positions)
#
# -- a plain matmul and a rope. Declaring an op the model does not call is not
# caught by any check here: it compiles, it probes GLUE_SUCCESS, and it is a
# different graph. The absence of a name from ops.py is the check.
#
# The q width is heads * HEAD_DIM = 8 * 512 = 4096. The 16384 that
# q_scale_rope's glue requires is that kernel's maximum and belongs to a kernel
# that is not on this path, which is what made the width look irreconcilable.
# heads is n_local_heads = n_heads // attn_tp_size, and the captured sparse
# attention's (1, 8, 512) is the served decode geometry.
#
# Weights are named after the model's parameters. Shapes are TORCH order; the
# generator reverses them into Synapse order. Every projection is
# transpose_b=true because F.linear(x, W) is x @ W.T.

tensor hidden_states 1x5120    bf16  4
tensor wq_a          1280x5120 bf16  5
tensor wkv           512x5120  bf16  6
tensor q_norm        1280      bf16  7
tensor wq_b          8192x1280 bf16  8
tensor kv_norm       512       bf16  9
tensor positions     1         i32   10
tensor table         512x64    f32   11

tensor query_input 1x1280   bf16  12
tensor kv_input    1x512    bf16  13
tensor qr          1x1280   bf16  14
tensor projected   1x8192   bf16  15
tensor projected3  1x16x512  bf16  16
tensor query       1x16x512  bf16  17
tensor kv          1x512    bf16  18

node gemm hidden_states,wq_a -> query_input  u8=0 u8=1
node gemm hidden_states,wkv  -> kv_input     u8=0 u8=1
node custom_deepseek_v41_attention_norm_bf16_gaudi2 query_input,q_norm -> qr f32=1e-20
node gemm qr,wq_b -> projected  u8=0 u8=1
node reshape projected -> projected3
node custom_deepseek_v41_rope_bf16_gaudi2 projected3,positions,table -> query
node custom_deepseek_v41_kv_norm_rope_bf16_gaudi2 kv_input,kv_norm,positions,table -> kv f32=1e-20 f32=0.001953125
