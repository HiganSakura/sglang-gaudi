# The attention output projection (WoA), decode path, from
# hpu_dsv41_woa_fp8_pt2.cpp's Woa::AddNode with rope_ = true.
#
#   q, qs = woa_rope_quant(x, positions, phase)   -- quantize + rotate
#   prod  = batch_gemm(q, w)                      -- the WoA weight, prepared fp8
#   out   = woa_scale(prod, scale, qs)            -- dequantize back to bf16
#
# Three nodes on the decode path; the file's five counted both the rope and
# non-rope branches. Shapes from rope_quant_meta and the glue's own checks,
# with tokens = 1.
#
# The `scale` tensor is the one that is not guessable: the glue wants it
# [1024, 1, 4] in Synapse order -- dims 3, maxSizes[0] == 1024, [1] == 1,
# [2] == 4 -- and a plausible-looking [1024, 4096, ...] is rejected. Likewise
# the weight must present as [1024, 4096, 4] for the gemm, since A is
# [K=4096, M=1, batch=4] and C is [N=1024, M=1, batch=4].
#
# Shapes are TORCH order; the generator reverses them.

tensor x      1x32x512    bf16  4
tensor pos    1           i32   5
tensor phase  512x64      f32   6
tensor q      4x1x4096    fp8   7
tensor qs     4x1x1       f32   8
tensor w      4x4096x1024 fp8   9
tensor prod   4x1x1024    f32   10
tensor scale  4x1x1024    f32   11
tensor out    1x4x1024    bf16  12

node custom_deepseek_v41_woa_rope_quant_gaudi2 x,pos,phase -> q,qs
node batch_gemm                               q,w         -> prod   u8=0 u8=0
node custom_deepseek_v41_woa_scale_gaudi2     prod,scale,qs -> out
