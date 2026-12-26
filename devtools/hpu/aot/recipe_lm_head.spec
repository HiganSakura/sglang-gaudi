# The final norm and the LM head, decode.
#
#   hidden = attention_norm(x, final_norm.weight)
#   logits = gemm(hidden, lm_head.weight)          transpose_b: F.linear is x @ W.T
#
# These are the two pieces of the step that have no custom kernel at all: the
# model's LM head is a generic ParallelLMHead and its norm is a generic RMSNorm,
# so this recipe is built from `attention_norm` -- which is the same RMSNorm the
# layers use -- and a gemm.
#
# **The vocabulary axis is why the logits come back rather than an argmax.**
# 129280 wide f32 is 517 KB per token, which is nothing next to a layer, and the
# argmax is then host code with no recipe at all. There is no built-in top-k or
# argmax, and for one token there is no reason to want one.
#
# The head is tied to the embedding in this model (`self.lm_head =
# self.model.embed_tokens` when the config says so), but it is declared here as
# its own weight so the recipe does not depend on that.
#
# Shapes are TORCH order; the generator reverses them.

tensor hidden          1x4x5120     bf16 4
# **`ones` needs a section of its own.** It was section 6, and so was
# `lm_head.weight` -- which is 1.32 GB at offset 0 of that section. Binding the
# weight therefore wrote over the 8-byte constant, and the `batch_gemm` that
# collapses the mHC stream read a weight where it expected ones. Every value
# above it came out zero, and the head reported `std 0.0000` over all 129280
# logits. Two tensors in one section share offset 0; that is only ever right
# when one deliberately overwrites the other, as `flat`/`logits` and
# `collapsed`/`normed` do.
tensor ones            1x1x4        bf16 9
tensor final_norm.w   5120         bf16 5
tensor lm_head.weight 129280x5120  bf16 6

tensor collapsed 1x1x5120 bf16 7
tensor flat      1x5120   bf16 8
tensor normed 1x5120     bf16 7
tensor logits 1x129280   f32  8

# The stream is (1, copies, hidden) and the norm wants (1, hidden). Collapsing
# it is a sum over the copies axis, which is a ones-gemm -- the same expression
# recipe_mhc_post.spec uses, and the same absence of a built-in reduction that
# makes it necessary.
node batch_gemm ones,hidden -> collapsed u8=0 u8=0
node reshape collapsed -> flat
node custom_deepseek_v41_attention_norm_bf16_gaudi2 flat,final_norm.w -> normed f32=1e-20
node gemm normed,lm_head.weight -> logits u8=0 u8=1
