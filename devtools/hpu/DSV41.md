# Serving DeepSeek-V4.1-Flash on one Gaudi card

Everything needed to serve the 1017 checkpoint on a single card, and to see the expert cache and the KV tiers while it
runs. A configuration is a **profile file**; the script turns it into the environment and the command line.

```
devtools/hpu/
├── dsv41_serve.sh                 the one entrypoint
├── profiles/
│   └── dsv41-1017-dp1.env         the whole configuration, one setting a line
└── README.md                      this file
```

## Prerequisites (once per host)

1. **The engram table service.** The checkpoint's engram tables are 91.6 GB a layer; the service holds them once per host in
   a sealed memfd and every rank maps them read-only, so nothing is copied at boot and no CUDA is involved:

   ```bash
   python -m sglang.srt.hardware_backend.hpu.dsv4.engram_service \
       --raw /data/DeepSeek-v4.1-Flash-1017 \
       --out /data/dsv41-1017/engram-service.json
   ```

   It prints `already running as pid …` when it is. The profile's `DSV41_ENGRAM_SERVICE` points at that file.

2. **The native operator library**, at the profile's `DSV41_NATIVE_LIBRARY_DIR`.

## Serve and measure

```bash
devtools/hpu/dsv41_serve.sh            # boot, then measure
devtools/hpu/dsv41_serve.sh --boot     # boot only
```

What this configuration produces, measured (`SERVING_PERFORMANCE.md` 590-616):

```
DP-X expert cache: 40 layers, 384 experts, 20 slots, 0.4 GB, paging from /data/DeepSeek-v4.1-Flash-1017
The server is fired up and ready to roll!
MoE slots: in=[250, 215, 209, 104] out=[9, 0, 0, 19] usable=1058/1158 (91%) slots_resident_after=20
status: 1 card(s), experts 800/800, kv pages {'vram': …}

greedy "The capital of France is"  -> ' Paris.'   (three runs of three, one ' Paris. The Eiffel')
teacher-forced continuation        -> [-0.55, -4.55, -2.50, -2.15, -0.08, -0.75]  (6 of 6 above uniform)
```

That reproduces the recorded reference and is stronger than it: 586 recorded 5 of 6 teacher-forced tokens above uniform with the
`' Paris'` token *below* it (-16.76); this build has all six above, with `' Paris'` at -0.55.

The cache was verified end to end on the way - with one-shot probes that have since been removed, because a probe is not a
configuration (`SERVING_PERFORMANCE.md` 607-612, 618): the checkpoint read is stable across repeats, the copy is byte-exact, the
ids the operator receives are slot ids, the slot still held the expert `slot_of` named at read time, `slot_of` and
`slot_expert` were inverses, the operator is invariant to which slot a page sits in, and the graph alone is deterministic.  What it took to get the *text* right was not the plumbing but the **admission
policy**: admit a tile's experts by routed-row frequency, release the experts a step did not choose, and break frequency ties
deterministically - 41% of prefill rows usable became 91%.

Not claimed: bit-identical determinism.  The decoded token is stable across runs; the logprob of that token is not (-1.3 to -1.9),
which is the numerical stack (bf16 patches, FP8 KV, HPU reductions) rather than the cache.  Vision reads an image to within a few
counts a channel (614): it reported `#C62222`/`#2A2AC2` for blocks whose files say `#C82828`/`#283CC8`.

## What runs, and why each part is load-bearing

| setting | why |
|---|---|
| `SGLANG_HPU_DSV41_RAW_DIR` | the checkpoint is the only weight source: 1253 dense + 234 wrapper-level tensors, the head from `head.weight`, the vision tower on the wrapper |
| `SGLANG_HPU_DSV4_PREPARED_MOE=1` | makes the quant method allocate the operator's plane layout instead of the checkpoint's packed one |
| `SGLANG_HPU_DSV41_EXPERT_RESIDENT_GB` | the slot pool's budget; 16 GB buys 20 of 384 experts a layer, so paging is exercised |
| `SGLANG_HPU_DSV41_ENGRAM_SERVICE` | the tables, read-only from RAM |
| `SGLANG_HPU_DSV4_STEP_HPU_GRAPH=1` | the port's own decode graph |
| `--disable-cuda-graph` | sglang's device-graph capture reports no HPU support; this is a *different* graph from the line above |
| `--json-model-override-args {"max_position_embeddings": 8192}` | the model ships 1,048,576 positions; serving 8k keeps each layer's RoPE cache ~8 MB instead of ~256 MB |

## Seeing the expert cache and the KV tiers

The page is `python/sglang/srt/disaggregation/hpu_state/ui/status.html`, served on the instance when the profile sets a
status directory:

```
http://127.0.0.1:30099/dsv41/          the page (per-layer expert heatmap, KV tiers, requests)
http://127.0.0.1:30099/dsv41/status    the JSON it polls
```

It reads the `card<N>.json` files the runner publishes into `DSV41_STATUS_DIR`, through the same `merge_status` the
prefill/decode proxy uses, so a single-card serve and the proxy cannot disagree about a number. A card file that fails to
parse is reported in `errors` rather than dropped, so the page shows a gap instead of a wrong total.

**Known gap, stated rather than hidden:** the *expert* numbers are live (the pool publishes them), and the KV object carries
the `vram`/`ram`/`disk` shape the page renders, but nothing yet supplies the per-tier KV page counts — the host-tier KV pools
live in `disaggregation/hpu_state`, and the runner does not hold a reference to them. Until that is plumbed the KV rows show
zeros. That is the next piece of this package, not a property of the cache.

## Tests

```bash
python python/sglang/srt/hardware_backend/hpu/dsv4/tests/test_status_server.py
```

`test_status_server` (4 cases: the totals are sums over the card files, a broken card becomes an error, the page polls the
endpoint this module serves, and mounting needs a directory) joins the seventeen model-free tests under
`python/sglang/srt/hardware_backend/hpu/dsv4/tests/`.
