# custom_deepseek_v41_mxfp4_k128_dequant_bf16_gaudi2 -- the fp4 expert weight
# dequantization, the one kernel in the MoE path that reads packed fp4.
#
# From hpu_dsv41_mxfp4_mme_pt2.cpp's `tiled_` branch of linear(), which is the
# path that uses kernels this build actually publishes. The `column_` branch
# next to it names custom_deepseek_v41_mxfp4_column_dequant_bf16_gaudi2, which
# is referenced in the sources but absent from the library (see fp4_notes.md).
#
#   decoded = k128_dequant(ids, q, s, lut) -> (n, k, tokens*experts) bf16
#
# The weights arrive as ordinary tensors -- i16 packing two fp4 values per
# element, with bf16 group scales alongside -- so no quantization metadata is
# needed anywhere. Shapes are TORCH order; the generator reverses them. The
# glue requires q.maxSizes[0] == s.maxSizes[0] * 8, and derives the output's
# first extent as q.maxSizes[1] * 128, which is why q's second axis is the
# intermediate size divided by 128.
#
# tokens=6, experts=6, k=5120, n=2304.

tensor ids 1x36             i32   4
tensor q   36x18x163840     i16   5
tensor s   36x18x20480      bf16  6
tensor lut 128              bf16  7
tensor out 36x5120x2304     bf16  8

node custom_deepseek_v41_mxfp4_k128_dequant_bf16_gaudi2 ids,q,s,lut -> out
