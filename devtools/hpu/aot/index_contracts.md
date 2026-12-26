# The index path's contracts, none of which the wrapper names tell you

Three ops, all probed to `GLUE_SUCCESS` at B1 decode:

```
index_scores(query, weights, cache, pages, positions, candidates)
    -> scores[512] f32, block_scores[64] f32

index_threshold(scores, positions) -> metadata[50] i32

index_emit(scores, positions, candidates, metadata) -> selected (1, 512) i32
```

**These are the three `indexer.py::runtime_index` composes for decode.** The
fourth thing it does -- a torch `sort` -- runs only when `select_reindex` is
set, which is `int(reindex and decoded_hot is None)`. Neither holds on the
served path, so the index path is entirely kernels and has no torch in it.

## The numbers that are in the glue and nowhere else

```
weights      BF16, rank 2, width 32      -- not the f32 the wrapper passes
cache        U8,   rank 2, width 68      -- fp4-packed rows, not decoded bf16
candidates   I32,  rank 2, width 2048
metadata     I32,  rank 1, width 50      -- exactly 50
scores       F32,  rank 1, width%64==0
selected     I32,  rank 2, width 512
params       three ints: (ratio in 1..2, reindex in 0..1, blocks in 0..1)
```

**`param[2]` is not the capacity the wrapper calls it.** `ops.index_scores`
names its third argument `capacity` and `indexer.py` passes `columns`, but the
glue checks `param[2] in {0,1}` and uses it as `param[2] ? 2048 : 512` for an
output width. It is a blocks flag. Passing a real capacity is rejected at the
first check, before any shape is looked at.

**The ranks are mixed within one node.** The glue computes
`vector = pages.dims == 1` and applies it to some checks but not others:
`pages`, `scores` and `metadata` are checked with `vector`, while `candidates`
and the outputs are checked without it and must be rank 2. So in one node some
tensors are 1-D and some are 2-D, and there is no rule that derives which.

Each of these fails with only `GLUE_INCOMPATIBLE_INPUT_SIZE` or
`GLUE_INCOMPATIBLE_OUTPUT_SIZE` -- ten numbers, two messages. The way through
was to read the glue and then probe each op on its own, which is why
`glue_probe` exists in this directory.

## What is not yet working

The three ops pass individually but the three-node graph does not compile, and
the failure is generic. Something about composing them -- most likely a section
or a rank that the graph's own layout imposes -- is not yet right. The contracts
above are the part that was hard; the composition is the part that is left.
