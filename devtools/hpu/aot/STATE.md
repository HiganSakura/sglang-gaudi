# Where the AOT path stands

## What works, verified

**The AOT compile path is integrated with sglang and runs a 40-layer forward pass
from serialized recipes.** Each item below was a defect found and fixed in this
stretch, and each is confirmed by a measurement rather than by inspection:

| | |
| --- | --- |
| `synMemCopyAsync` had no `argtypes` | ctypes truncated every 64-bit address to 32 bits |
| staging via `synHostMap`'d `create_string_buffer` | replaced with `synHostMalloc`; step 1.9x faster |
| sections page-rounded | contiguous at 128 bytes; addresses byte-identical to the vendor's launcher |
| `synRecipeAttribute` indices 0/1/2 | are 0/4/5/6 |
| bf16 sections sized at 4 bytes/element | taken from the tensor's own dtype |
| one large `synDeviceMalloc` failing silently | chunked |
| double bridge init, unguarded acquire | one init, always acquired |
| `ones` sharing a section with the 1.32 GB head weight | its own section |
| constants never supplied | supplied, and each verified by moving the output |
| the stage seam, `cache` vs `a_kv` | wired |
| expert ids where the kernel wants **slot** ids | layers went from identity to computing |
| the mHC mix is pipelined across layers | recipes rebuilt with a `pre_mix` input |
| the attention scale, per-layer rope theta | from the reference |
| `_FILLED` constants bound as bf16 into f32 tensors | they were the right *length*, wrong *values* |
| **the KV cache is never threaded** | **the attention was reading a zeroed section** |

**The last one is the largest.** `kv_write`'s inputs *are* the caches, mutated in
place; its only outputs are two layout tensors nothing reads. The driver owns them
now, passes them in and reads them back, and `kv_write` runs **after** stage 1
because it consumes stage 1's `a_kv`.

```
before   b_attn_out nonzero 0/4096      attn_hidden nonzero 0/5120
after    b_attn_out nonzero 4096/4096   attn_hidden nonzero 5120/5120   std 1.29 / 3.48
```

## What it produces now

```
prompt 'The capital of France is'   5 tokens
6 tokens in 90393.9 ms (15065.7 ms/token at 40 layers)
ids  [109738, 100706, 60862, 23089, 31930, 107913]
text ' iombonanadock itertools<CJK> pant breakthroughs'
```

**A sequence, with the position advancing, the KV cache accumulating and the
attention computing. The text is not the model's.**

## What is still not right, and each has a definition to copy

**1. The compressed half of `cache` is zeros.** `cache` is 2816 rows and only the
first 256 -- the sliding window -- are populated. `ARCHIVE.md` builds the
rest as `unpack_fp4(main.index_select(0, physical))`, and `physical_rows`
(`state.py:218`) maps logical rows through a **`block_table` ring** built in
`__init__`. **For a step inside the window this is correct** -- my tests run at
positions 0-10 -- so this is not the current blocker and becomes one past 256.

**2. The engram is absent entirely.** `engram_layer_ids = [1, 14]`, and
`Engram.forward` writes a gated n-gram lookup into the residual stream. Its
definition is in the reference and the fork; nothing here implements it.

**3. `indices`'s `selected` half** comes from the index recipe directly, without the
`physical_rows` mapping the seam applies to it. Same ring table as (1).

**4. Nothing has been compared against the reference numerically.** Every fix above
was validated by *moving the output* or by *matching a definition*, and neither is
the same as agreeing with a reference implementation on the same input.

## The next step, and why it is the right one

**Run the vendor reference on one layer with the real weights and compare the hidden
state.** `~/src/deepseek-v41-reference/inference/model.py` is a minimal PyTorch
implementation with the same checkpoint's weights; `load_real_weights.py` already
maps the keys. One layer, one token, CPU is enough.

**That turns "the text is not coherent" into "tensor X differs at layer N by this
much"**, which is the only form of the question that can be answered rather than
searched. **Everything else in this document was found by making the system produce a
different answer; this is the measurement that has not been made.**
