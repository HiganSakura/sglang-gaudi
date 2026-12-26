# The served decode attention: custom_deepseek_v4_sparse_attn_bf16_gaudi2.
#
#   out, maxlogits, lse = sparse_attn(q, cache, indices, sink, scale)
#
# This is the branch the served step actually takes. `decoded_kv_state` is a
# constructor flag set False, so `decoded` is always false, `ops.mla` is never
# called, and `_output` runs instead:
#
#     output = ops.sparse_mla(query, cache, indices, self.weights.attn_sink, self.scale)
#
# The geometry is the decode capture's, not a derivation:
#
#     q       (1, 8, 512)      -- heads = n_local_heads = 8
#     cache   (2816, 512)      -- 256 SWA rows + 2560 compressed
#     indices (1, 640)         -- 128 window entries + 512 selected
#     sink    (8,)
#     scale   (1,)
#
# 2816 and 640 are exactly the two torch.cat results the non-decoded branch
# builds, so this is the served shape rather than a guess. The 5-token capture
# had the same cache and index geometry with q at (5, 8, 512), which is what a
# fixed-size cache and index layout should look like.
#
# `cache` and `indices` are inputs here because they are block state, built
# outside by index_select over the paged caches; this declaration is the
# attention itself.
#
# Shapes are TORCH order; the generator reverses them.

tensor q       1x64x512  bf16  4
tensor cache   2816x512 bf16  5
tensor indices 1x640    i32   6
tensor sink    64        f32   7
tensor scale   1        f32   8

tensor out       1x64x512  bf16  9
tensor maxlogits 1x64      f32   10
tensor lse       1x64      f32   11

node custom_deepseek_v4_sparse_attn_bf16_gaudi2 q,cache,indices,sink,scale -> out,maxlogits,lse
