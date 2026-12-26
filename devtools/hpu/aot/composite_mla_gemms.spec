# The two gemms of the MLA chain, with the custom kernels bypassed.
#
# mla_shared_kv, mla_exp_bf16 and mla_normalize_bf16 are custom kernels whose
# arithmetic is not restated anywhere in the sources read so far, so a
# reference for the whole chain is not possible. Their operand orders are not
# what this checks. What it checks is the pair of built-in gemms between them,
# which carry synGEMMParams with different flags and take the same tensor --
# kv0 -- in two different orientations:
#
#   logits  = gemm(q, kv0)      synGEMMParams{transpose_a=false, transpose_b=true}
#   product = gemm(probs0, kv0) synGEMMParams{transpose_a=false, transpose_b=false}
#
# q and probs0 stand in for the outputs of the kernels that would produce them.
#
# Dims scaled down to kv=16, heads=4, width=8. Shapes are TORCH order; the
# generator reverses them into Synapse order, which is what the glue checks.

tensor q       4x16   bf16  4
tensor kv0     8x16   bf16  5
tensor probs0  4x8    bf16  6
tensor logits  4x8    f32   7
tensor product 4x16   f32   8

node gemm q,kv0       -> logits   u8=0 u8=1
node gemm probs0,kv0  -> product  u8=0 u8=0
