# The index path, decode, as three of the five index kernels.
#
#   scores, block_scores = index_scores(query, weights, cache, pages, positions, candidates)
#   metadata             = index_threshold(scores, positions)
#   selected             = index_emit(scores, positions, candidates, metadata)
#
# indexer.py::runtime_index composes these three, and the fourth thing it does --
# a torch sort -- runs only when `select_reindex` is set, which is
# `int(reindex and decoded_hot is None)`. Neither holds on the served decode
# path, so the sort is not on it and the index path is entirely kernels.
#
# This is what `_attention_state` was standing in for: the seam needs `indices`,
# and `indices` is this, not a call into the model's Python.
#
# Shapes from the glue, which is stricter than the wrapper's names suggest:
#
#   q           3-D bf16, maxSizes[0]==128, maxSizes[1]==32, maxSizes[2]==batch
#   weights     bf16, 2-D, width 32   -- and it is BF16, not the f32 the wrapper
#               takes; the wrapper passes it through, so the caller's dtype is
#               what the kernel sees
#   cache       u8, 2-D, width 68     -- the fp4-packed rows, not decoded bf16
#   candidates  i32, 2-D, width 2048
#   score       f32, width a multiple of 64, and 1-D because `pages` is 1-D:
#               the glue sets `vector = pages.dims == 1` and then requires the
#               scores to be 1-D too
#
# **Every node needs `i32=1 i32=0 i32=0` or it will not compile.** The
# glue's first check is `nodeParamsSize == 3*sizeof(int)`; with no params
# the size is 0 and the node is rejected before a single shape is examined.
# That is why all three passed glue_probe and none compiled: the probe
# supplied the params and the declaration did not.
#
# `params` is three ints, and the third is NOT the capacity the wrapper calls
# it: the glue checks `param[2] in {0,1}` and uses it as
# `param[2] ? 2048 : 512` for the output width. It is a blocks flag.
#
# And the two that follow:
#
#   index_threshold  output width is exactly 50 -- the glue checks
#                    `rows(outputTensors[0], 50, DATA_I32, vector)`
#   index_emit       takes that 50-wide metadata and emits 512 i32, which is
#                    `param[2] ? 2048 : 512` again
#
# Probed to GLUE_SUCCESS with params (1, 0, 0). Three of these numbers are in
# the glue and nowhere else, and each fails with only "rank or extent is wrong":
# the metadata width of 50, and the fact that `candidates` and `selected` are
# rank 2 while `scores`, `pages` and `metadata` are rank 1. The glue uses
# `vector = pages.dims == 1` for some checks and not others, so the ranks are
# mixed within one node.
#
# Shapes are TORCH order; the generator reverses them.

tensor query      1x32x128 bf16  4
tensor weights    1x32     bf16  5
tensor cache      1x68     u8    6
tensor pages      1        i32   7
tensor positions  1        i32   8
tensor candidates 1x2048   i32   9

tensor scores       512 f32 10
tensor block_scores 64  f32 11
tensor metadata     50  i32 12
tensor selected     1x512 i32 13

node custom_deepseek_v41_index_scores_gaudi2 query,weights,cache,pages,positions,candidates -> scores,block_scores i32=1 i32=0 i32=0
node custom_deepseek_v41_index_threshold_gaudi2 scores,positions -> metadata i32=1 i32=0 i32=0
node custom_deepseek_v41_index_emit_gaudi2 scores,positions,candidates,metadata -> selected i32=1 i32=0 i32=0
