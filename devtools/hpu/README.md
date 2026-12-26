# Intel Gaudi2 serving tools

Scripts for the models this tree serves on Gaudi2. Each server is driven by a **profile** under `profiles/`; the
script turns it into the environment and the command line. Build Rust and native code on the Gaudi host only.

## Qwen3.8-27B (production, port 30200)

One single-card server a card (DP1, radix cache on, ports 30201-30204) behind sgl-model-gateway's `cache_aware`
policy on :30200, which sends a request to the card holding its prefix and spreads load across cards otherwise.

| File | Purpose |
|---|---|
| `qwen38_fleet.sh --profile qwen38-27b-card-radix` | Boot the per-card servers and the gateway; `--cards 3 --join` adds a card, `--restart` rolls cards one at a time through the gateway (no downtime) |
| `qwen38_gateway.sh --build` / `--profile ...` | Build sgl-model-gateway on the host / start it in front of the fleet |
| `qwen38_serve.sh --boot --profile P [--cards N --port P]` | Boot one server from a profile (`profiles/qwen38-27b-*.env`) |
| `qwen38_stop.sh [--port P \| --gateway]` | Stop every Qwen server, one card's server, or the gateway |
| `qwen38_aot.sh` | Compile the card-free AOT recipes a profile names (`rust/sglang-hpu-moe`, `qwen_aot`) |
| `profiles/qwen38-27b-card-radix.env` | Production: a server a card, radix cache, recipes of `qwen38-27b-dp4-radix` |
| `profiles/qwen38-27b-dp4-prod.env` | The earlier layout: cards 0-3 as one DP4 server, radix cache off |
| `profiles/qwen38-27b-mtp-lowload.env` | MTP speculation at low load (greedy only for now) |
| `serve_agg_bench.py`, `serve_single_stream.py`, `serve_ttft.py` | Aggregate, single-stream and time-to-first-token probes |
| `serve_routing_check.py`, `serve_gateway_compat.py` | Prefix reuse through the gateway; gateway vs direct answers (chat, stream, tools, JSON, logprobs) |
| `serve_greedy_set.py` | Greedy outputs of fixed prompts, for comparing configurations |

Routing, measured 2026-11-16 on cards 0-2 (real weights, `serve_routing_check.py`, six concurrent 23K-token chats of
four turns plus six requests sharing a 23K-token system prompt): `cache_aware` reused the prefix of 23 of 23 follow-up
requests (99.2% of prompt tokens cached, TTFT 0.18 s against ~5-10 s cold); `round_robin` on the same cards 9 of 15
(59.7%, 2.61 s). The policy compares a character ratio, so short prompts sharing a template look alike; with
`--balance-abs-threshold 4` they still spread (16 streams 8/4/4 requests a card); with the default 64 every request of
a 16- and a 64-stream run went to one card (529 and 1,270 tok/s). `serve_agg_bench.py` through the gateway on 3 cards:
16 streams 665 tok/s, 64 1,659, 256 3,607 (the 256 run with threshold 8).

### Tiered KV cache (HBM + host RAM + disk)

`profiles/qwen38-27b-card-tiered.env` keeps the radix tree's prefixes past HBM with SGLang's hierarchical cache: every
cached node is written through to host RAM (`--hicache-size` GB a card) and to the card's directory on /data, and a
hit on an evicted prefix loads it back (disk to RAM to HBM) instead of recomputing it. A hit needs the KV of every
prefix token (64 KiB a token) and the GDN state where the prefix ends (75 MiB a state), so the host keeps one state per
2048-token chunk of KV. Not in production yet (card 3, port 30304).

| File | Purpose |
|---|---|
| `python/sglang/srt/hardware_backend/hpu/kv_tier.py` | Gaudi host pools (KV, GDN state) under the stock HiCache controller, and the disk backend |
| `rust/sglang-hpu-kv-tier` (`_kv_tier`, `build_kv_tier.sh`) | Disk records (one file a stored node, key index, O_DIRECT, re-indexed at boot) and the parallel host row copy |
| `serve_tier_check.py` | A long prompt as an HBM, RAM and disk (after a restart) hit: greedy text and logprobs against the HBM hit |
| `serve_capacity_check.py` | How many distinct cached conversations survive |
| `kv_tier_probe.py`, `kv_tier_disk_probe.py` | Bandwidth of each transfer stage on a card; disk tier throughput without a card |

Measured 2026-11-16 on card 3 (real weights, one server, `--hicache-size 64`: 614K tokens + 300 states on the host,
400 GB disk tier):

| | 40K-token prompt | 100K-token prompt |
|---|---|---|
| cold (recompute) | 9.76 s | 33.10 s |
| hit from HBM | 0.64 s | 1.13 s |
| hit from host RAM (after 360K tokens of other prompts) | 0.85 s | 1.58 s |
| hit from disk (after a restart) | 1.93 s | 3.63 s |

Every hit gave the HBM hit's greedy text and token logprobs exactly (max difference 0). 40 distinct 20K-token
conversations, then each again: 40 survive with tiers (revisit TTFT median 0.59 s), 13 with the radix cache alone
(the other 27 recompute, ~4.0 s). Aggregate decode (`serve_agg_bench.py`, 256 tokens) is unchanged: 518 / 1,240 /
1,879 tok/s at 16 / 64 / 256 streams with tiers, 525 / 1,253 / 1,742 without; an HBM hit costs the same (0.65 s at
40K). Boot takes ~65 s instead of ~40 (64 GB of host rows zeroed and pinned staging).

Transfers (`kv_tier_probe.py`, 8192 tokens): the card copies to and from pinned memory at ~25 GB/s, pageable ~9, and a
copy into a fresh tensor at 1.3; torch's CPU `index_select` gathers host rows at 1.9-6.2 GB/s, the Rust row copy at 43
(scatter 50). So a transfer goes through pinned staging with the Rust copy on the host side: KV backup 14.8 GB/s, load
15-16 GB/s (40K tokens in ~170 ms), was 0.7 GB/s with torch ops into fresh tensors. Disk reads run at ~3.3-4.9 GB/s (a
40K prefix in ~0.8 s), writes ~2 GB/s in the background; a failed read is logged and recomputed.

## MiniMax-H3 Ref2VA (sglang-diffusion; BF16 TP6 port 30210 on modules 2-7)

Production H3 is the **Ref2VA** partition (`/data/MiniMax-H3/Ref2VA`, `--model-variant ref2va`) since 2026-11-18:
video + audio from reference material, task `ref2va` only. A request needs at least one condition with role
`reference` (image, video, video with soundtrack, or audio) and may add first/last keyframes; text-only (`t2va`) and
`fl2va` requests are not served. The FL2VA partition (`/data/MiniMax-H3/FL2VA`, t2va + fl2va) stays on disk; the
two share every file except `transformer/` (the shared ones are hard links, checked against the hub's SHA-256).

`profiles/minimax-h3-bf16.env` is TP6: 56 heads and the 14336-wide MLP do not split 6 ways, so the DiT zero-pads them
to 60 and 14340 at load (`_tp_padded`; the AOT recipes, `minimax_h3_aot.sh --tp 6`, pad the same way: one recipe set for
every rank), the 32-channel audio head is replicated, and the Qwen3-VL encoder (64 heads, 8 KV heads) folds over rank
pairs (`replica_slices`). References lengthen the packed sequence: an image reference by the rows below, a reference video by
as many as the target. Clips are 1-15 s (`MINIMAX_H3_MIN_DURATION_SECONDS` lowered from the
released 4 s; a clip rounds up to 17n+5 frames: 1 s is 39 frames / 1.625 s, 2 s 56, 3 s 73, 4 s 107, 15 s 362). Rows
with a text prompt (`minimax_h3_rows.py`): 1 s 12288, 2 s 17344, 3 s 22464, 4 s 32640, 5 s 37760, 10 s 73408, 12 s
88704, 13 s 98944, 14 s 104000, 15 s 109120; a reference image is resized to a 2048 short edge and adds its VAE rows
plus as many Qwen-VL tokens (square ~8.3k and 16:9 ~14.4k measured, 4:1 ~33k by the resize rule). The recipes
(`/data/minimax-h3/aot-tp6-ref2va-15s`) are a bucket every 640 rows from 12800 to 130560 (`--rows
3968,4480,$(seq -s, 12800 640 130560)`, 562 recipes, 80 s card-free, 345 MB): a bucket of R takes R - 640 < live <= R,
so the ladder has no gaps, and a longer request fails at its first forward ("no AOT block bucket holds N rows"). 130560
is the last ladder step under the kernel library's 131072-key bound (`kMaxKeys`, arbitrary; raising it changes the
library identity and needs every recipe recompiled): 15 s takes one 16:9 or square image reference, or two square ones;
15 s with a 4:1 image or a reference video is refused (by row count a reference video fits up to ~8 s). The attention kernel
(`csrc/hpu/minimax_h3`) keeps a row's first 38912 keys in vector local memory and re-reads longer rows' tail from HBM;
TP6 forward vs eager (`minimax_h3_aot_tp_check.py`, hidden cosine vs the eager noise floor): 47936 rows 0.99927 /
0.99926, 73408 rows 0.99932 / 0.99928, 130496 rows (15 s, the largest bucket) 0.99913 / 0.99927 (video logits 0.99981 /
0.99981, audio 0.99965 / 0.99965). HBM at 130496 rows: the check's AOT forward peaks at 48.1 GiB allocated a card
(transformer shard, AOT buffers 6.8 GB, workspace 6.4 GB, eager pre/post); the server adds the Qwen3-VL encoder and
VAEs (~30 GB) on a 96 GB card. `aot-tp6-ref2va` (32640-98560, the previous ladder) is kept for rollback; `aot-tp6`
(FL2VA's recipes) was compiled under the previous
kernel library and is refused by identity now; an FL2VA server takes `aot-tp6-ref2va` (same DiT config).

Measured (5 s 1344x768, 50 steps, TP6): one 1024x1024 image reference (46080 rows) 114.1 s with the default Spectrum
(`H3_SPECTRUM=11,5,1.0`), 326.3 s every step (`"enable_spectrum": false`, `minimax_h3_request.py --exact`; 6.45 s a
forward); Spectrum vs every step PSNR 25.9 dB / SSIM 0.866. Image reference + first frame (47360 rows) 120.2 s; a 9 s
audio reference (38400 rows) 84.2 s; a 5 s reference video with soundtrack (V2V, 81920 rows) 308.4 s, all with Spectrum.
Clip-length extremes, a 1344x768 (16:9) image reference, Spectrum: 1 s (bucket 26880) 54.1 s request (denoise 45.1 s,
decode 1.2 s; 39 frames, 1.625 s with AAC audio); 15 s (bucket 123520) 642.7 s request (denoise 621.1 s, VAE decode
11.5 s; 362 frames, 15.08 s with audio). A 10 s clip at 88320 rows denoised in 333.3 s.

Spectrum 11/5/1.0 vs every step (2026-11-21, `minimax_h3_spectrum_ab.sh`, seed 2101, outputs in
/data/minimax-h3/spectrum-compare): Spectrum runs 16 of 49 forwards, and its denoise is 3.00-3.03x faster in every
case (5 s image, image + speech, reference video, fast motion, text, 10 s). Detail (Laplacian) stays within 1-5% and
text and identity hold. The gap is motion: gait/pose phase drifts (wolf 5 s: 19.0 dB, LPIPS 0.24, worst mid-clip) and
frame-to-frame motion is 2-9% lower. Speech and lip timing are unchanged (mouth-motion correlation 0.94 at lag 0), but
ambient and effect audio is 1-8 dB quieter, mostly below 1 kHz. Warmup 16 (16/5/1.0, 20 forwards, denoise 154 s vs 124 s)
lifts the wolf to 24.7 dB / LPIPS 0.13 with motion and audio level closer, but not the reference video (LPIPS 0.28 ->
0.30) or fast motion (0.15 -> 0.18) for +25% denoise, so 11/5/1.0 stays the default; a tighter window after the same
11-step warmup (11/3/0.5) changes nothing. `minimax_h3_request.py --wait-idle 120` holds a test request until the
production queue has been empty for 2 minutes.

Audio: the audio VAE decode was wrong on Gaudi from the first H3 deployment (every clip's soundtrack was the same
noise, correlation 0.85-0.96 between unrelated clips). Gaudi eager computes an in-place add into a conv1d output
wrongly (64 channels x 2000 samples: SNR -3 dB; out of place 137 dB); the audio VAE now updates layer outputs out of
place. `minimax_h3_audio_vae_check.py`: card vs CPU decode 118.3 dB (was -0.4), reference-audio encode 101.7 dB.
The reference-audio resampler is torchaudio's (`Resample` defaults) in-tree: the Habana torch build has no torchaudio.

### Request contract (`POST /v1/videos`)

```json
{
  "model": "MiniMaxAI/MiniMax-H3",
  "prompt": "The dog from <Picture 1> runs toward the camera; its bark matches <Audio 1>.",
  "task": "ref2va",
  "seconds": 5,
  "target": {"short_edge": 768, "aspect_ratio": "auto", "duration_seconds": 5.0},
  "conditions": [
    {"type": "image", "uri": "data:image/jpeg;base64,...", "role": "reference"},
    {"type": "audio", "uri": "https://example.com/bark.wav", "role": "reference"},
    {"type": "image", "uri": "file:///data/.../first.png", "role": "keyframe", "frame_index": 0}
  ],
  "num_inference_steps": 50, "flow_shift": 12.0, "audio_flow_shift": 3.0, "seed": 3101
}
```

- `target` is required. `aspect_ratio` `auto` is 16:9 for ref2va (references never set the canvas); the finite ratios
  are `21:9`, `16:9`, `4:3`, `1:1`, `3:4`, `9:16`. `short_edge` 768.
- `conditions[].type`: `image`, `video` (its soundtrack, if any, is also an audio reference), `video_audio` (requires a
  soundtrack), `audio`; `role`: `reference`, or `keyframe` for an image with `frame_index` 0 or -1. A video reference
  may set `start_time_seconds` (default 0). Prompt tags count each modality from 1 in condition order: `<Picture N>`,
  `<Video N>`, `<Audio N>`.
- `uri`: `file://` or an absolute path (inside the pod: /data is mounted at the same path), `data:<mime>;base64,`
  (checked: an 80 KB image), `base64://`, `http(s)://` (fetched by the pod itself, without a proxy; not exercised
  here). No `s3://`. Formats: PNG/JPEG/WebP images (ratio 1:4 to 4:1); MP4/MOV/Matroska/WebM video; WAV/MP3/FLAC/
  OGG/M4A audio.
- Rejected synchronously (HTTP 400 `detail`): a missing `target`, no conditions, an unknown condition type. A `t2va` or
  `fl2va` task is queued and then fails (`status: failed`, `error.message`: "task 't2va' is not served by MiniMax H3
  partition 'ref2va'"), as does a request past the row ladder.
- `"enable_spectrum": false` runs every step (about 3x slower); the default skips steps with Spectrum.
- Poll `GET /v1/videos/{id}` (`status` queued / in_progress / completed / failed), then `GET /v1/videos/{id}/content`
  (MP4, H.264 + AAC 32 kHz stereo). Outputs live in /data/minimax-h3/outputs for 24 h.

| File | Purpose |
|---|---|
| `minimax_h3_serve.sh --profile minimax-h3-bf16` | Boot from `profiles/minimax-h3-{bf16,fp8}.env` |
| `minimax_h3_stop.sh [PORT]` | Stop an H3 server and its workers |
| `minimax_h3_request.py PORT OUT.mp4 --reference image=PATH [--host IP] [--exact]` | One clip through `/v1/videos` |
| `minimax_h3_compare.py REF.mp4 TEST.mp4` | Per-frame PSNR/SSIM and audio of two same-seed clips |
| `minimax_h3_video_compare.py REF.mp4 TEST.mp4 [--json --sheet --side-by-side]` | PSNR/SSIM/LPIPS by fifth of the clip, flicker, sharpness, audio log-mel L1, contact sheet |
| `OUT=... HOST=... minimax_h3_spectrum_ab.sh NAME SECS PROMPT TYPE=PATH` | One request every step, then with Spectrum (`SPECTRUM=W,N,F` to override), then the comparison |
| `minimax_h3_aot.sh` | Compile the DiT block recipes card-free (`rust/sglang-hpu-moe`, `h3_aot`) |
| `minimax_h3_dit_check.py`, `minimax_h3_vae_check.py`, `minimax_h3_aot_block_check.py`, `minimax_h3_aot_tp_check.py` | Card vs CPU/eager checks |
| `minimax_h3_audio_vae_check.py VAE_DIR SPEECH.wav [--per-module]` | Audio VAE encode/decode, card vs CPU |

Block-sparse attention (`h3_aot --sparse-window PREFIX,RADIUS` compiles `attention_sparse` recipes; a request sends
`"sparse_attention_dense_steps": N`) is not deployed: with 1024,4096 attention takes 35.8 of 68.8 ms a block, but the
clip moves to ~18-19 dB from every-step and ~20-22 dB from Spectrum-only for 8 s of an 82 s Spectrum request. The
production recipes have no sparse attention, so such a request fails. `profiles/minimax-h3-fp8.env` (TP2, modules
4-5) is kept but not deployed.

## Qwen4-35B-A3B (one card, text only)

`Qwen/Qwen4-35B-A3B` (`qwen4_moe`: 30 GDN + 10 sparse-attention (QSA) layers, 256 BF16 experts a layer with top-8
routing and a shared expert, hyper-connections of four streams, one n-gram (PLE) layer) and its abliterated BF16
conversion, each on ONE card through the Qwen4-Exp classes. Production (the FP8 profile on card 7) runs prefill and
decode from recipes compiled ahead of time with no card - see "Ahead-of-time prefill and decode" below. Without an AOT
directory in the profile, prefill runs the layers eagerly and a decode step is compiled graphs only
(`Qwen4ExpModel._compile_decode_parts_for_hpu`: one a layer, the QSA plan, the n-gram layer's input, the final mix),
recorded twice a batch size and then launched from Rust as one program (`dsv4/step_replay.ProgramReplay`, 44
launches).

| File | Purpose |
|---|---|
| `qwen38_serve.sh --boot --profile qwen4-35b-a3b-card` | The released checkpoint (`/data/Qwen4-35B-A3B`), module 0, 127.0.0.1:30400 |
| `qwen38_serve.sh --boot --profile qwen4-35b-a3b-abliterated-card` | The abliterated checkpoint (`/data/Qwen4-35B-A3B-abliterated`), 127.0.0.1:30401 |
| `qwen38_stop.sh /data/Qwen4-35B-A3B-abliterated` | Stop that model's server (the argument is the model path) |
| `qwen38_serve.sh --boot --profile qwen4-35b-a3b-cpu-reference` | The same model code on the host CPU (16 threads, prefill only), 127.0.0.1:30402; `QWEN4_REFERENCE_MODEL=` picks the checkpoint. It opens the profile's card too: stop the card's server first |
| `reference_check.py card PORT OUT.json` then `reference PORT OUT.json` | The card's greedy tokens and top-20 logprobs, scored in one prefill pass on a reference server (or on the card itself: decode against prefill); `card ... 32 4` generates four prompts at a time, `same A.json B.json` compares two recordings |
| `op_probe.py` | Eager ops that are wrong or refused on a card, against CPU |
| `qwen4_mlx_to_hf.py` | MLX affine-quantized Qwen4 MoE to BF16 safetensors (how the abliterated checkpoint was made) |

What is where: 65.4 GB of weights on the card (64 GB of them experts; the vision tower adds 0.8 GB); the 38 GB n-gram
table in host RAM (`--ple-offload-embedding`, the only offload), with the token history, the 64-bit hash and the row
gather on the host and only the gathered rows ([tokens, 16, 128] BF16) sent to the card. The measurements below up to
the production paragraph were taken text-only, without the prefix cache, at 32K context and 4 running requests. `QWEN38_EAGER_PIPELINE=0 qwen38_serve.sh ...` makes a failing eager op raise where it is called.

Measured 2026-12-04 on module 0 with every layer eager (abliterated checkpoint unless said; the decode numbers since
are in the table below):

- Boot: weights in 50-55 s from the page cache (162 s cold), ready ~15 s later. Card 72.0 GB used after boot (2.5 GB
  KV rows for 131K tokens, 1 GB of state slots), 79.4 GB after a 26K-token prompt; scheduler 43 GB resident on the host.
- Decode (`serve_single_stream.py`): 482-488 ms a token = 2.1 tok/s at 40 and at 3030 prompt tokens; four streams
  share a step (7.4 tok/s together). Prefill ~830 tok/s a 2048-token chunk (3K tokens 4.9 s, 5.8K 7.7 s, 26K 31.9 s);
  a prompt length seen for the first time also compiles the GDN prefill graphs for that length (8.1 vs 7.7 s).
- Where a decode step goes (py-spy on the scheduler with `QWEN38_EAGER_PIPELINE=0`, 474 samples, so +-5 points; the
  synchronous step is 5-8x slower than the served one): the 10 attention layers 35% (QSA indexer 23%, q/k/v 6%, sparse
  attention and KV write 5%), hyper-connection mix/combine 28%, MoE 18% (routed experts 9%), the 30 GDN layers 16%.
  It is op count, not arithmetic: nothing in the step is compiled.
- Correctness (`reference_check.py`, six prompts of 7 to 4451 tokens, 32 greedy tokens each): the CPU reference's
  top-1 is the card's token at 187 of 192 positions for both checkpoints, the first token of every prompt included;
  the card token's |logprob difference| is mean 0.038 / median 0.0017 / max 0.74 (released) and 0.040 / 0.0014 / 0.84
  (abliterated). The card's own decode against its own prefill, the rounding floor of BF16 logits: 186 of 192,
  0.037 / 0.0015 / 0.92. The 4451-token prompt asks for one of 260 stored facts and is answered correctly.

Decode speed, stage by stage (module 0, abliterated checkpoint, `serve_single_stream.py 30401 4`, 70 prompt tokens,
512 output tokens; repeated runs of one build agree within ~0.3 ms). At 3030 prompt tokens the last row is the same
15.3 ms: the sparse attention reads a fixed number of tokens and the indexer scores the full request table.

| Change | ms a token | tok/s |
|---|---|---|
| Eager layers (2026-12-04) | 488 | 2.0 |
| Compiled decode parts: mix + input projection, and output projection + combine + MLP mix + MoE + combine, two graphs a layer around the GDN step graph or the eager QSA indexer and attention | 176 | 5.7 |
| A sparse-attention layer as ONE graph: the indexer (ring and compressed-key writes, scoring, top-k, expansion), the K/V write and the attention join the parts; the step's QSA metadata is planned once (`qsa_backend.DecodePlan`, request table at full width so shapes depend on the batch size only) | 45.9 | 21.8 |
| The step as a replayed program: the n-gram layer's decode (`Qwen4ExpPLELayer.decode_step`), the first layer's widening and the final mix compiled too (an eager op has a new recipe each call and cannot be replayed); the host's part of a step (n-gram hash and row gather, history commit) runs around the program | 25.2 | 39.7 |
| A GDN layer as ONE graph (`gdn_hpu.decode_step` inside it, the layer's pool offset a tensor so the 30 layers share the graph): 103 -> 43 launches, bit-identical outputs | 25.3 | 39.6 |
| The step's eager ops off the card's queue: the QSA plan is a graph inside the program (`HPUQwenSparseAttnBackend.plan_decode`), and the n-gram batch of a decode step is laid out on the host (`_prepare_ple_decode_batch_on_host`: one device-to-host copy for tokens and state slots instead of four, none after the launch); bit-identical outputs | 15.7 | 63.8 |
| The indexer's block-to-token expansion without its stable argsort (`expand_packed_qsa_block_indices`: the batched top-k already packs valid blocks first); bit-identical outputs | 15.2 | 65.8 |

Where the 15.7 ms step is, by leaving a piece out of the graphs (wrong outputs, timing only; one run each, runs
repeat within ~0.3 ms): the MoE block of the 40 layers 3.9 ms (its routed experts' gather and two batched matmuls 1.65
of that - the 48 MB of expert weights gathered a layer is not what bounds the step), the indexer and sparse attention
of the 10 attention layers 3.5 ms (0.35 ms a layer; the stable argsort 0.8 ms and the top-512 of 8192 0.9 ms of that,
the in-graph K/V write 0.2 ms), the GDN step of the 30 GDN layers 1.2 ms. The rest, ~7 ms, is the 81 hyper-connection
mixes and 80 combines, the projections, and what is outside the program (LM head, sampler, the host's n-gram work).
The program's own timer gives 12.9 ms on the card and 1.4 ms on the host for its 44 launches.

Four streams together: 7.4 tok/s eager, 85 with the compiled layers, 111 with the replay, 142 with the eager ops gone
(`serve_agg_bench.py 30401 4 200`, warm; two streams 84); over 560 tokens a stream 99 / 139 / 169 tok/s at 2 / 3 / 4
streams. A batch size seen for the first time stalls its step for 10-30 s while its program is recorded and bound
(1, 2, 3 and 4 each, once a server lifetime): run `serve_agg_bench.py 30401 N 32` for N = 1..4 after a boot. The replay
is exact: the six prompts' tokens and top-20 logprobs are bit-identical with and without it, and across server
lifetimes (`reference_check.py same A.json B.json`).

Where a step went before the replay (py-spy `--idle` on the scheduler, 2399 samples): 97% of the thread inside
`run_batch`, 54% in Dynamo's call wrappers and the bridge around the 100 graph calls - the step was bound by the host,
not the card.
With the replay (same probe): the program is 12.9 ms on the card (its own sampled timer) and 1.4 ms on the host;
the other half of the 25 ms step was the ~40 eager ops around it (each ~100 us on the card's queue, serial with the
program) and five device-to-host copies - `_plan_decode` 10%, the n-gram batch and its commit 28% of the thread,
most of it waiting in a copy. Merging a GDN layer's three graphs into one changed nothing measurable (launches are
~12 us each from Rust).

Correctness of the last row (`reference_check.py`, the six prompts, 32 greedy tokens each): against the CPU reference
(16 threads, 3 min of prefill) the reference's top-1 is the card's token at 186 of 192 positions, the first token of
every prompt included, |logprob difference| mean 0.052 / median 0.0014 / max 1.79 (eager, above: 187, 0.040 / 0.0014 /
0.84); against the card's own prefill 186 of 192, 0.054 / 0.0007 / 2.98, and with the prompts generated four at a
time 186 of 192, 0.028 / 0.0005 / 0.46. One prompt carries most of the mean (0.13 against the reference, 0.21 against
the card's prefill): its continuation passes through router ties, below. Every build from the replay on produced
bit-identical tokens and top-20 logprobs for these prompts, so the CPU figures, taken on the replay commit, hold for
the last row. Prefill is unchanged: 3030 tokens in 3.7 s warm (818 tok/s). Card: 79.3 GB used after these runs.

The router's BF16 logits tie at the top-8 boundary in about a third of the layer calls (191 of 600 measured), and a
compiled graph's top-k breaks a tie differently from the eager op (and from the CPU's): a part's output then differs
by up to 2.7 at magnitude 39, against one BF16 step (0.25) without a tie. That is where runs of the same prompt
part ways, on the card and against the CPU reference alike.

Gaudi findings the model code works around (`op_probe.py` reproduces the first three):

- int64 is stored in 64 bits but computed in the low 32 (add, mul, xor, remainder, where, index_select, index_put);
  the n-gram hash multiplies by ~2^44, so on the card it was wrong without an error.
- A gather of int64 data does not compile (QSA block index expansion gathers int32).
- `torch._assert_async` raises `RuntimeError: stoi` whatever the condition; with the eager pipeline on, the error
  surfaces at some later read (`sglang.srt.utils.async_probe.assert_on_device`).
- Inductor has no Gaudi device and Triton has no driver: hyper-connections and the shared-expert gate are tensor ops.

- A compiled part must not store a tensor on a module: the indexer's `apply_rope` goes through
  `get_cos_sin_with_position`, which leaves `position_cos` on the embedding. Compiled, that is a graph output Dynamo
  rebinds after every call; a replayed program binds it by address when the two recordings happen to agree, and its
  held-tensor check then stops the server at the 500th call after any prefill (seen once, in an ablation run). The
  decode step rotates from the cache instead (`QSAIndexer.apply_rope_from_cache`).

Production since 2026-12-05 (`qwen4-35b-a3b-abliterated-card`, k8s `qwen/qwen4-abliterated`, module 7): 256K context,
8 streams, prefix cache, images. Measured against the earlier 32K / 4-stream / text-only deployment on the same
prompts (`reference_check.py same`: the six prompts' tokens and top-5 logprobs bit-identical, with and without the
vision tower and prefix cache), alternating the two servers:

- Request-table width. The indexer scores every compressed block of the request table, so the step costs by the
  table, not by the longest request: one stream 15.2 ms at a 32K table, 16.2 at 128K, 16.9 at 256K. A step now
  plans at 32K or the full width, whichever holds its longest request (`HPUQwenSparseAttnBackend.decode_width`), one
  program per (batch size, width); `qwen4_warm.py PORT 8 --long-tokens 34000` records all 16 (10-50 s each).
- Decode: one stream 14.7-15.3 ms (same as before), 4 streams 151-157 tok/s (150), 8 streams 240 tok/s (200-token
  requests, `serve_agg_bench.py`). A 256K-width step: 75 tok/s single stream at 40K tokens.
- Long context: needle found at 120K (prefill 157 s) and 250K tokens (prefill 358 s, ~700 tok/s).
- Prefix cache (`extra_buffer`): the chunked GDN prefill snapshots a row's state at its track chunk inside the
  compiled core; a decode step on the 256-token grid copies the working slot (GDN, n-gram conv window and history)
  after the replayed program. A repeated 3030-token prompt starts in 0.69 s instead of 3.6 s (3008 tokens cached);
  a second turn after a 700-token answer reused 6144 tokens (a decode snapshot) and matched its cold run.
  `serve_prefix_cache_check.py`: 5 of 7 scenarios token-identical to cold; the two others part at near ties (the two
  tokens within 0.4 in both runs, read in opposite order), the drift router ties give any change of batch shape.
  Two Gaudi traps on the way: a device `gather` over the int64 ping-pong mapping does not compile, and a pinned host
  allocation waits ~3 ms behind the busy card (it was taken every decode step: 17.1 ms a step).
- Images: the base's tower (`qwen4_mlx_to_hf.py graft`, 333 tensors, byte copies; the abliterated language model's
  names, dtypes and shapes all match the base's) through transformers' `Qwen3VLProcessor`; `qwen38_vision_check.py
  30401 Qwen4-35B-A3B-abliterated` all 14 checks, `qwen38_image_stress.py --model Qwen4-35B-A3B-abliterated`
  fixed-size rounds clean (one random size answered "红色" for red).

2026-12-06, sampled decode. With the checkpoint's sampling defaults (temperature 1, top_k 20, top_p 0.95, which the
chat endpoint applies to a client that sets none) one stream decoded 44 tok/s against 65 greedy; every measurement
above was greedy. The stock torch sampler after the replayed step is ~16 eager ops and a device `torch.multinomial`
whose generator bookkeeping holds the host ~1.5 ms (`sampler_probe.py`, host-wait column), on a host-bound step;
with the sampler ablated to an argmax, sampled requests ran at 15.1 ms like greedy ones. Gaudi now samples in one
compiled graph a batch shape with a uniform drawn on the host (`hardware_backend/hpu/sampling.py`: the stock kept set
over the top-k candidates, an inverse-CDF draw); logprobs and seeded requests keep the stock path. Sampled 1/4/8
streams 44/106/173 -> 60/180/266 tok/s (`decode_load.py --sampling model`), greedy unchanged.

FP8 (2026-12-06, `qwen4-35b-a3b-abliterated-fp8-card`, production on module 7): `qwen4_mlx_to_hf.py fp8
--experts-only` writes the routed experts in E4M3 within Gaudi2's +-240 with one FP32 scale an output channel
(`w8a8_fp8` with `ignored_layers`; relative weight error 2.6%). They run as gathered FP8 batched GEMMs in decode and
as all-experts FP8 GEMMs in prefill, one compiled graph a 256-token block (`moe_bf16.py`; a dynamic scale an
activation row). The KV cache is FP8 too (writes clamped to +-240); the indexer keys stay BF16 (640 B a token).
Weights 40.8 GB (66.2 BF16): 1M context, a 3M-token KV pool (30 GiB), 15.3 GiB left for prefill and vision (BF16
profile: 256K, 384K tokens, 14.3 GiB). Against the BF16 profile on module 0, same tools and code:

| | BF16 | FP8 experts + FP8 KV |
|---|---|---|
| greedy tokens (6 prompts x 256), scored by the other model: top-1 / top-5 overlap / top-5 \|dlogit\| | 1479 / 4.40 / 0.62 (by FP8) | 1488 / 4.39 / 0.65 (by BF16) |
| the same, BF16 scoring its own decode (the floor) | 1488 / 4.48 / 0.54 | |
| GSM8K 5-shot, 400 questions (`sglang.test.few_shot_gsm8k`) | 0.850 | 0.860 |
| needle 64K / 250K, prefill | found, 85 / 284 s | found, 63 / 251 s |
| needle ~1M (30% and 70% depth) | (256K context) | found, prefill 2648 / 2659 s |
| `qwen38_vision_check.py` / `serve_features_check.py` | all ok / 0 failures | all ok / 0 failures |
| `serve_features_check.py --tool-rounds` (40 a run) | 100/100 | 118/120 (two single misses, each passing on rerun) |
| decode 1 / 4 / 8 streams, checkpoint sampling (`decode_load.py`) | 58 / 177 / 264 tok/s | 58 / 187 / 288 tok/s |
| the same, greedy | 60 / 185 / 250 tok/s | 59 / 204 / 296 tok/s |

Dropped on the way: FP8 projections too (`fp8` without `--experts-only`): 1.3 GB less, but ~1 ms a decode step
slower (each FP8 linear quantizes its input) and a tool-result follow-up's first token moved from "The" (-0.68) to
"I" (-0.92). The eager FP8 prefill MoE: ~15 more eager ops a block than BF16, a 250K prefill 342 s. A 1M-token request
decodes at a 1M request table (22 ms a step); 32K-256K requests keep the 256K table (16.9 ms), so the warm-up records
24 programs (`qwen4_warm.py PORT 8 --long-tokens 34000 263000`, ~18 min). Prompt logprobs run in 256-row chunks
(`SGLANG_LOGPROB_CHUNK_SIZE` in the profile): at 2048 the vocabulary top-k asked an 8.15 GB workspace and the server
died after a 250K prefill.

Not done: MTP in production (see the MTP section below and "Ahead-of-time prefill and decode"), fused kernels for
the hyper-connections, the BF16 expert gather and the indexer (the step is ~100 small nodes a layer), a compiled LM
head and sampler, more than 8 streams (each batch size is two more recorded programs).

### Ahead-of-time prefill and decode (production since 2026-12-08)

Every forward of the FP8 card profile comes from Synapse recipes compiled with no card in `rust/sglang-hpu-moe`
(`src/aot/qwen4.rs` prefill layers - GDN, GDN + n-gram, QSA in causal / dense-selected / sparse modes, embed, final,
grouped FP8 MoE; `src/aot/qwen4_decode.rs` decode - the head program (embedding, QSA plan, layer 0) launched while
the host gathers the n-gram rows, then layers 1.. and the final mix; compiler `src/bin/qwen4_aot.rs`). The server
binds them by name and launches them from Rust (`hardware_backend/hpu/aot_qwen4.py`; `SGLANG_HPU_QWEN4_AOT_DIR` in the
profile; `SGLANG_HPU_QWEN4_AOT_CHECK=1` compares every layer with the torch path in the server). Nothing compiles while
serving and the boot needs no prefill warm-up.

| Step | Command |
|---|---|
| Native library (TPC kernels + op module) into a new dir | `qwen4_native_build.sh /data/qwen4/native-NAME/lib` |
| Recipes for a profile (card-free, ~2 min, 352 recipes) | `qwen4_aot.sh --profile qwen4-35b-a3b-abliterated-fp8-card` |
| Deploy | point the card profile's `QWEN38_NATIVE_DIR` / `SGLANG_HPU_QWEN4_AOT_DIR` at NEW dirs (a live server has the old ones mapped), commit, fast-forward the main checkout, `kubectl -n qwen rollout restart deploy/qwen4-abliterated` (~4 min to Ready, warm-up included) |

Recipes depend on the profile's pools, context and chunk size, the checkpoint and the native library: recompile after
changing any of them. Prefill chunks are 8192 tokens (`QWEN38_CHUNKED_PREFILL`): the grouped experts' weight gathers
amortize over 4x the rows of 2048; a running decode waits up to ~1.2 s for one chunk.

Measured on module 0 (2026-12-09, against the first AOT build on card 7): prefill 8K tokens 1.40 -> 0.98 s, 20K 4.06 ->
3.06 s; cold 128K 24.8 s, 256K 57 s (was 105), a 337K-token chat 85 s (was 164); a cached 337K-token chat turn's
first token 0.21 s (was 1.32 with only the turn cache, ~2.5 s before; `qwen4_chat_ttft.py`). Answers: reference prompts identical to the
build before; final-answer checks (`qwen4_answers.py`: fact lookups and sums at 1.6K-28K tokens, GSM8K, GSM8K
after 24K tokens of distractors) 115/116 prod vs 114-115/116 new, long-context GSM8K 143/150 prod vs 146/150 new.
What moved the numbers:

- QSA long-context selection (aa18375727): pass 1 bisected each prefill row 31 times over all its blocks and its mask
  pass did six reductions per 64 blocks over the whole row, so a QSA layer grew ~1.6 ms per 1K tokens of context
  (8192 rows: 156 ms at 64K, 462 at 256K, 824 at 500K). Rows of >= 16384 groups now take superblock (16-block) maxima,
  the top block_topk superblocks as candidates (exact: they hold every block at or above the row's threshold), the
  bisection over the candidates, the blocks above / at the threshold packed as bits by the graph, and
  `qsa_select_emit_sparse`, which reads only the nonzero mask words: 87 / 136 / 226 ms, output bit-identical.
  Benchmark with realistic positions (`qwen4_aot_bench.py` with `AOT_REAL=1 AOT_CTX=N`; `qwen4_aot_cmp.py` runs one kind from two AOT dirs on the same inputs): zero-filled positions hide it.
- GDN projections: q|k|v and z as separate GEMMs and the output gate in 2-D (a column slice reshaped per head cost
  ~3 ms a layer at 8192 rows); the QSA dense mask built per 4-token group (~9 -> ~3 ms).
- Chat serving (`serving_chat.py`): a long rendered prompt is encoded a template turn at a time (split before
  `<|im_start|>`, probed at startup to give identical ids), each turn's ids cached by its text, so an agent session's
  next turn encodes only its new turns (293K tokens: 0.6 s -> 0.007 s); text-only requests to this multimodal model
  send their ids instead of decoding them to text for the tokenizer manager to encode again.
- `--enable-cache-report`: responses carry `usage.prompt_tokens_details.cached_tokens` (sub2api and clients read the
  cache rate from it).

Tried and dropped (numbers in the commit messages): FP8 sparse prefill attention (`QWEN4_SPARSE_FP8=1`: the gathered
attention 47.5 -> 27.6 ms a layer, but ~7% end to end at 30K and it flipped a borderline greedy token), capacity-based
MoE (real routing is very skewed: the top expert takes 1.7-7K of 65K routes), custom MoE TPC kernels (slower than the
fused graph), the native `mixture_of_experts` op (21 us an expert; FP8 variants fail on Gaudi2), GDN chunk-recurrence
rewrites, dense attention past 16K keys, fused decode kernels (a graph node costs ~3-4 us whatever its size and the
GEMVs already read weights at bandwidth; even a no-op fused mix kernel only reached 15 of 22 us, so fusion caps at
~10-15% of decode). MTP with an AOT verify (branch `qwen4-mtp`, 6ea28ba4b4) works but decodes slower (90 vs 102 tok/s
greedy at one stream: ~20 ms of host and draft work a cycle) and is not token-identical to plain decode.

An earlier parallel prototype of the AOT decode layer (GitLab main ea44e6eacf..c307a7ba13, merged as history only)
measured the same: one GDN layer 151.5 / 215.5 / 315.6 us at 1 / 4 / 8 rows against the replay layer's 148.6-199.8 /
212.6 / 317.7 (the same nodes cost the same), and folding the MLP combine into the next layer's norm (`gdn_p`) saved
only 1-4 us a layer. Gaudi2 TPC has no vector-lane-to-scalar move: `v_*_st_l_v` then `s_*_ld_l` (as in
`dflash2_score_select`) reads scalar local memory, not what the vector store wrote.

Decode speed against the bandwidth bound (2026-12-07). Instruments: `qwen4-35b-a3b-abliterated-fp8-dev` (the
production checkpoint and 32K-table programs on a free module), `qwen4_speed.sh PORT LOG` (warm, `decode_load.py`
512+512 tokens at 1/4/8 streams sampled and greedy, the server's own gen tok/s and the program's sampled device time),
and a device trace (`HABANA_PROFILE=profile_api_light` at boot, `/start_profile` with `activities ["HPU"]` while a
request decodes, `hpu_step_trace.py DIR [--recipe ID]`).

Bytes a step at one stream: routed experts FP8 1.0 GB, GDN projections 2.0, attention projections 0.57, hyper-connection
mixes 0.68, shared experts 0.25, LM head 1.0, router/state/KV ~0.3: ~5.8 GB, 2.4 ms at 2.45 TB/s (~420 tok/s).
Where the step was (trace, one stream): ~5,300 device nodes (a GDN layer 89 nodes in 231 us, an attention layer 233 in
467 us), MME busy 3.5 ms, TPC 6.7, engines idle between dependent nodes 4.0; the LM head 0.44 ms outside the
program; and ~2.3 ms a step with the card idle while the host hashed the n-gram history and gathered its rows.

| Change (commit) | program device ms, 1 / 4 / 8 streams | TPOT ms sampled 1 / 4 / 8 | TPOT greedy |
|---|---|---|---|
| Production build cf1a430584 | 12.61 / 15.00 / 20.40 | 15.5 / 18.6 / 24.5 | 15.8 / 18.2 / 23.9 |
| n-gram hash in numpy, rows by one `index_select` (`decode_rows`) | 12.51 / 15.40 / 20.20 | 14.8 / 18.2 / 23.5 | 14.7 / 17.7 / 22.7 |
| router: top-k of the logits, 8-wide softmax; one GEMM for a hyper-connection's down projection and inject gate | 12.17 / 14.84 / 19.65 | 14.5 / 17.5 / 22.9 | 14.5 / 17.1 / 22.2 |

Server-side gen throughput with all three (`Decode batch` lines): 71 / 234 / 358 tok/s sampled, 71 / 240 / 368 greedy
(1 / 4 / 8 running). At one stream: ~5.8 GB in 14.1 ms a step = 0.41 TB/s, 17% of the bound.
Measured and dropped: a GDN layer's two input projections as one GEMM (12.17 -> 12.15: they already ran side by side);
Habana's `mixture_of_experts` op (BF16 ~171 ms a call with 256 per-expert tensors, the FP8 forms fail on Gaudi2).
Gate of the shipped build against production: production's greedy tokens scored by it 1489/1536 (= production's own
floor), its tokens scored by production 1474 (its own floor 1467), GSM8K-400 0.840 and 0.850 (two runs), needles 64K /
250K / ~1M found (prefill 96 / 309 / 2077 s), vision all ok, features 0 failures, tool rounds 40/40.

Production since 2026-12-07 ~04:25 (module 7, cut over through a standby on module 0, no downtime): 1 stream TPOT 14.8 ms sampled / 14.7 greedy (`decode_load.py` against :30250 under live traffic), 8 streams ~360 tok/s in the server's `Decode batch` lines (288 before), program device 20.2 ms at 8.

What is left, measured: (1) node latency - the step is ~5,000 small TPC nodes; the hyper-connection mixes/combines,
norms and casts alone are ~1,400 fused TPC nodes (1.3 ms); (2) the routed experts' weight gather (`index_select` of
FP8 weights, then batched GEMMs): 0.7 ms at one stream, and the cause of the +7.5 ms from 1 to 8 streams (8 tokens x 8
experts x 3 MB copied and read again each layer) - a TPC GEMV that reads experts in place is the next lever; (3) the
indexer's top-512 of 8192 blocks (bitonic sort, 76 us an attention layer at the 32K table); (4) ~1 ms a step between
the sampled token reaching the host and the program starting (copy, Python, bind), plus 0.26 ms inside the program
waiting for the n-gram rows; (5) the LM head (0.44 ms, BF16, at ~2.3 TB/s).

MTP speculative decoding (2026-12-07; not in production: slower than plain decode so far). Dev profile
`qwen4-35b-a3b-abliterated-fp8-mtp-dev` (`QWEN4_MTP_STEPS=k`, NEXTN chain, topk 1, the grafted head). How it runs:
target verify and the draft's extend are rows of the replayed decode program (`Qwen4ExpModel._replay_decode`, key
rows/width/rows-a-request/length shift): attention takes each row as a decode row of its own length, a GDN layer
steps each request's chain in the graph (`gdn_hpu.verify_chain`) and keeps the state after each token in its own
buffers (`_HPUVerifyState`), committed after acceptance without a read of the card (n-gram history deferred to the
next access); sampled verify is `hpu.spec_chain.verify_chain_sampled` (exact for top-1 drafts: Monte Carlo 200k draws
within 0.0007 of the target's kept distribution). Greedy output equals plain decode on the first verify rows and parts
later at small top-2 gaps (`serve_tie_check.py`): the chain's compiled FP32 math rounds the activation's BF16 cast
differently from the decode kernel (`gdn_verify_check.py`: state error 3e-3 compiled, 1e-7 eager); with the native
kernel in the verify (k=0, unreplayed) the output was identical to production.

Acceptance (`qwen4_mtp_accept.py`, k=3, 6 prompts x 256 tokens a type; tokens a verify at k = 1 / 2 / 3):

| | chat | code | Chinese |
|---|---|---|---|
| sampled (checkpoint defaults) | 1.68 / 1.97 / 2.05 | 1.73 / 2.12 / 2.25 | 1.70 / 2.03 / 2.12 |
| greedy | 1.73 / 2.06 / 2.14 | 1.84 / 2.30 / 2.44 | 1.74 / 2.12 / 2.24 |

Device a cycle at one stream, k=2: verify 15.3 ms (3 rows; a 1-row decode is 12.2), draft extend 0.8, draft step
0.7 = 16.8 ms for ~2.0 tokens (8.4 ms a token if the host kept up). Measured (`qwen4_speed.sh`, same session):

| | TPOT ms 1 stream sampled / greedy | server gen tok/s 1 / 4 sampled | 1 / 4 greedy |
|---|---|---|---|
| plain decode | 14.0 / 13.9 | 73 / 229 | 74 / 233 |
| MTP k=1 | 16.2 / 14.3 | 55 / 188 | 71 / 231 |

Why it loses: the host. A cycle takes ~30 ms of wall time against ~17 of device: ~20 ms in the spec worker (draft
glue ~5, verify prep ~6 incl. the n-gram rows, extend ~4, commit 2) plus ~11 in the scheduler loop, and three
waits serialize it with the card - the n-gram rows need the drafts on the host (inherent while the table is host
side), `resolve_seq_lens_cpu` reads the lengths back before every step (`needs_cpu_seq_lens`: the QSA program picks
its request-table width from host lengths), and the draft extend reads the verify's result. Next: give the programs
an upper-bound host length (seq_lens_cpu + k + 1 is enough for the width and the RoPE check), make the draft extend
and draft steps read nothing, and cut the eager glue (eager_runner buffer fill, logits processor, verify-input
build); then measure k=1 vs k=2 again (k=2 wins on device by ~3%). QSA's per-request pending ring holds one group
(4 slots), so a verify row past a group boundary can overwrite members of the group an earlier row compresses (and
a rejected row from the previous verify can): harmless below the 2048-token indexer budget, needs a ring of 8 before
long-context use.

Host side of a decode step (2026-12-07, dc616ea8e1, c18da88e0d; `hpu_step_gaps.py` on a `profile_api_light` trace
shows the card's idle between two steps with the host calls in the same window). A step is two replayed programs:
the layers before the n-gram layer (0-1, ~0.23 ms) queued behind the copy of the step's tokens to the host, so they
run while the host hashes the n-grams, and the rest, bound (`ProgramReplay.prepare`) before the tokens arrive. The
n-gram rows are gathered into host memory mapped for the card (`synHostMap`; a torch pinned tensor is not, and a
Synapse copy from one page-faulted the card) and copied by the program on its own stream
(`StepProgram.set_host_copies`). Greedy text bit-identical. Server gen 1/4/8 streams, module 0:

| | sampled | greedy |
|---|---|---|
| before (3aeec9eb24) | 73.5 / - / - | 74.4 / - / - |
| two programs + program-copied rows | 76 / 243 / 369 | 77 / 249 / 380 |

Still idle a step (trace, 1 stream): ~0.45 ms of host between the tokens' arrival and the second program's first
recipe (batch build, hash and gather, launch), ~0.47 ms before the n-gram layer's recipe starts (it starts late even
with the row copy ablated: not the rows), and ~0.45 ms of small eager ops of the next batch between sampling and the
token copy. MTP after the draft-extend fix (an eager write into an empty slice in `compute_position_torch` cost ~3
ms a cycle): k=2 greedy 79-89 tok/s at 1 stream, 262 at 4, 209 at 8; sampled 50-64 / 249 / 156 - it still loses
sampled and at 8 streams, so it stays off.

Warm-up crash fixed (2026-12-07, e7ab81ae64): the production pod's first warm-up after a00687484f failed 3 times with
`StepReplayError: qwen4-decode(1, 32768, 1, 0): 238 intermediates would take 40.6 GiB` (bindings of 12288 MiB =
8 B x the 1.5G elements of a layer's FP8 k or v pool, "not live"). Cause: the server POSTs `/freeze_gc` after its
warm-up request, before `qwen4_warm.py` records the programs, and `gc.get_objects()` skips frozen objects, so the
replay's live-tensor scan saw the KV pools only while some later view of them happened to be alive. The scan now
thaws the collector for its duration (`step_replay.gc_visible`). Verified: 3 consecutive full-profile boots + full
warm-ups (48 programs each, ~21 min) on module 0 with no error; greedy output identical to production's
(`serve_tie_check.py`, 6/6 prompts).

Device trace after that (dev profile, 1 stream, 6 steps, `hpu_step_trace.py`; wall time a step by node, overlapping
nodes each counted): fused TPC nodes 1.26 ms (~1,370 nodes), expert weight gather (`index_select` of FP8 w13/w2,
`gather_fwd_hf8`) 0.70 ms + scales 0.10, indexer top-k bitonic sort 0.72, GDN decode kernel 0.42, GDN in_proj_ba /
in_proj_qkvz / out_proj GEMMs 0.38 / 0.35 / 0.26, LM head 0.44. Tried and dropped: an 8K request-table width
(`DECODE_WIDTHS = (8192, 32768, 262144)`, so short requests sort 2,048 blocks instead of 8,192): program device
1 / 4 / 8 streams 11.66 -> 11.63, 15.15 -> 14.34, ~19.4; server gen sampled 76 / 235 / 362 -> 76 / 249 / 371, greedy
75 / 239 / 372 -> 77 / 254 / 383. Nothing at one stream (the sort overlaps other work there), +3-6% at 4-8 streams
for requests under 8K tokens only, against 16 more programs to warm - not worth a gate.

Experts read in place instead of gathered (2026-12-08, measured, not serving): a TPC kernel
(`csrc/hpu/flashinfer_gaudi` `moe_fp8_gemv`, `hardware_backend/hpu/moe_fp8_inplace.py`) reads each routed FP8 expert
by the router's id with exact FP32 accumulation, on a load-time layout (w13 [H, E, 2I], w2 [E*2, I, 1024], lane
orders in the kernel header). Kernel alone: 1 token w13 9.6 us + w2 8.1 us, 8 tokens 69 + 43 us (1.2-1.85 TB/s).
`moe_fp8_probe.py` (layers chained in one graph, us a layer, serving `fp8` vs `inplace`, two runs): 1 token 56-64 /
59-66, 4 tokens 116-124 / 102-116, 8 tokens 187-198 / 165-194; 256-token prefill block 1.70-1.74 ms / 1.82-1.85 ms.
Served (dev boot, `qwen4_speed.sh`): gen sampled 74.7 / 233.5 / 361 tok/s, greedy 72.9 / 237 / 373 - the gathered
path's numbers within noise, so it was not gated. Why: a layer is ~10 small serial nodes either way (quantize, split
sum, SiLU, quantize, weighted sum, ~2-3 us each) and the gathered path overlaps its gathers with the MME; the copy is
not the cost it looks like in the trace. Next for this lever: fuse the activation quantize/SiLU/split sums into the
kernels (fewer serial nodes) and lift the w2 kernel from 1.2 TB/s. Native build of it: `qwen4_native_build.sh OUT`
(one at /data/qwen4/native-inplace/lib from c0573729ed). Gaudi2 TPC facts found on the way: E4M3 is `f8`
(`minifloat`), `h8` is E5M2; a scalar operand reaches the vector unit as its whole 32-bit register (lane i gets byte
i % 4), so an 8-bit scalar needs its byte in all four; this tpc-clang never applies `pipelined`; a k-loop iteration
costs ~30 cycles whatever its width, so two rows an iteration doubled the rate.

Fused glue around the in-place GEMVs (2026-12-08, 601642a6d1 + 876015ff94, serving path): `moe_fp8_act` (split sum,
SiLU * up, E4M3 activations with one scale a route, the router weight folded into that scale, natural byte order by
converting each 64-lane chunk into byte slot q of `v_convert_f32_to_f8_b`) between the two GEMVs, and the down GEMV
indexing its own H blocks, so a decode layer is x quantize + gate/up GEMV + act + down GEMV + one sum (~10 nodes at
1 token, was ~16). Probe us a layer 1 / 4 / 8 tokens: 43.1 / 83.7 / 140.1 vs gathered 55.3 / 112.1 / 186.3; 256-token
prefill block 1.81 vs 1.69 ms (+7%: the untransposed [H, E * 2I] GEMM, 0.51 vs 0.40 ms). Served (dev, qwen4_speed.sh):
gen sampled 79.9 / 250.9 / 395.4, greedy 81.3 / 255.3 / 403.1 tok/s (gathered 76 / 235 / 362, 75 / 239 / 372); device
11.33 / 14.43 / 18.72 ms a step. The FP8 profiles use native /data/qwen4/native/lib and recipe cache
recipes-fused (dev: recipes-dev). Tried and dropped: one point a 256-lane vector over all of K (activation quantized
per 128 in the up kernel, routes summed in the down kernel) - correct but 2-4x slower kernels: TPC scalar global loads
are the limit (16 per 16 rows was slower than 4 word loads + byte shifts; a point must own >= 1024 lanes a row so its
x loads amortize), and 256-byte rows 256 KB apart run at a third of the rate. Compiled `fp8.view(uint8).to(int32)` is
a value cast, not a bit view. Gate (full fp8-card profile, module 0, /data/qwen4/gate-876015ff94): reference
score top-1 31/32, top-5 4.78/5 (previous build 4.62); vision ok; features "tool result answered" sampled flake 1 of 4
runs (previous build 2 of 4); tool rounds ok; GSM8K-400 0.848 (previous 0.840-0.860); needles 64K / 250K / 1M OK,
1M prefill 2023 s (previous 1996-2077). Greedy text parts from the gathered build early (FP32 accumulation).

Hyper-connection kernels (2026-12-08, bcf8ddbfc0, serving path up to 64 tokens): `hc_combine_norm` (the previous
block's combine R + out * 2 sigmoid(inject / 4) and the next mix's per-stream Gemma RMSNorm, one point a stream of a
token), `hc_norm` (the norm alone, a layer's first mix) and `hc_mix` (sigmoid(up) * normed, mean over the 4 streams)
around the mix's two GEMMs (`hardware_backend/hpu/hc_fused.py`, `GatedResidual.combine_mix`; Qwen4's hc_lowrank is
256, so both projections stay on the matrix unit). `hc_probe.py` (40 layers chained, us a layer, 1 / 4 / 8 tokens):
tensor ops 52.6 / 51.8 / 45.7, kernels 37.5 / 38.5 / 41.4; 1-token device span 2.04 -> 1.44 ms, 886 -> 486 nodes,
the 159 GEMMs (0.70 ms) are the rest. Served (dev, qwen4_speed.sh): gen sampled 82.2 / 260.6 / 401.3, greedy 83.0 /
268.1 / 418.3 tok/s; device 10.82 / 13.85 / 18.15 ms a step (was 11.33 / 14.43 / 18.72). Native lib
/data/qwen4/native-hc/lib (FP8 and BF16 Qwen4 profiles), recipe caches recipes-hc / recipes-hc-dev /
recipes-bf16-hc. TPC lessons: a dependent vector load exposes ~50-80 cycles unless loads are grouped ahead of their
uses in the source (load 8 rows, then 8 MACs); loops with runtime bounds do not unroll and serialize their loads;
more than ~30 live vectors fails with "Too many vector spills". Tried and dropped: the down/inject products as
per-stream partial sums in the combine kernel, finished in the mix kernel (no matrix-unit node) - 60-120 us a layer.

GDN decode kernels (2026-12-08, 736040753b): `gdn_conv_gate` (the conv step + SiLU over q|k|v read from the input
projection, the shifted window written in place to the [layers, slots, 3, W] conv pool, and decay = exp(-exp(A_log)
softplus(a + dt_bias)) / beta = sigmoid(b) from in_proj_ba) and `gdn_gated_norm` (per-head RMS norm * w * sigmoid(z),
z read from the projection) around the native recurrent step (`gdn_native.conv_gate` / `gated_norm`,
`Qwen4ExpLinearDecoderLayer.hpu_decode_step`). Their constants (taps-major conv weight, -exp(A_log), FP32 dt_bias) are
made in `precompile_kernels_after_loading`: Qwen4 builds its decode parts in `__init__`, before the weights exist, and
constants made there were garbage (greedy text broke at the first decode token). `gdn_fused_probe.py` (30 layers, the
projections excluded, device us a layer from its trace, 1 / 8 tokens): tensor ops 23.0 / 61.6, kernels 11.6 / 50.0;
conv windows bit-equal to the PyTorch reference. Served (dev, qwen4_speed.sh): gen sampled 90.6 / 276.9 / 422.6, greedy
91.7 / 282.5 / 435.5 tok/s; device 9.78 / 12.85 / 17.22 ms a step (was 10.82 / 13.85 / 18.15). Native lib
/data/qwen4/native-gdn/lib, recipe caches recipes-gdn / recipes-gdn-dev / recipes-bf16-gdn. `hpu_step_trace.py
--timeline` lists a recipe's nodes in start order (`--recipes N` lists more recipes): a GDN layer is one ~170 us recipe
and an attention layer one ~400 us recipe; the MoE router's torch.topk (bitonic, ~11 us) runs in all 40 layers - most of
the "indexer top-k" time in earlier traces. The native recurrent step itself is 17 us a layer at 1 token and 92 us at
8 (~140 cycles a value row: two full-vector reductions and a one-element store a row); issuing four rows' loads a step
ahead changed nothing. Gate (full card profile, module 0): reference top-1 31/32, top-5 4.69 (previous 4.62); vision,
features, tool rounds ok; needles 64K / 250K / 1M OK (1M prefill 2018 s); GSM8K-400 0.825 and 0.823 - the production
build measured the same way that day (fresh boot, GSM8K first) gave 0.833 against its gate's 0.853, so GSM8K-400 moves
~0.02 with the conditions. The probe's front check: conv output and beta bit-equal to the tensor ops, decay within
6e-6 (both 7.6e-6 from float64 at large |g|).

MoE router top-k kernel (2026-12-08, a129e6fb77): `moe_route_topk` (top-8 of the 256 router logits + softmax over the
kept ones, ties to the lower id, int32 ids; `hardware_backend/hpu/route_topk.py` wraps each decode-sized TopK, batches
over 64 rows keep torch) replaces torch.topk's bitonic sort (~11 us a layer in all 40 layers). `route_topk_probe.py`:
weights within 1.2e-7 of the torch path, id sets differ only at BF16 ties. Served (dev): device 9.41 / 12.55 / 16.65 ms
a step (was 9.78 / 12.85 / 17.22), gen sampled 93.7 / 283.4 / 439.2, greedy 94.9 / 291.6 / 454.3 tok/s. Gate
(module 0, gate-a129e6fb77): reference top-1 30/32, top-5 4.66; vision, tool rounds ok; features "tool result
answered" sampled flake 1 of 3; GSM8K-400 0.848; needles 64K / 250K / 1M OK (1M prefill 2025 s). Native lib
/data/qwen4/native-route/lib, recipe caches recipes-route / recipes-route-dev / recipes-bf16-route.

QSA decode selection kernels (2026-12-08, 2b061f0373): the attention layer's recipe was ~400 us, of it ~46 us
torch.topk over every block of the request table (8192 at the 32K table, 262144 at 1M) and ~45 us of
expand_packed_qsa_block_indices + position -> cache row lookup (~50 integer nodes). `qsa_select_threshold` (one row a
member: exact bisection over bits 30..0 of the scores' F32 bits - the indexer's scores are sums of relu, >= 0, so the
bits order as integers - bounded by the row's complete groups, then per 64-block chunk the bit masks of blocks above /
at the threshold and the counts before it) and `qsa_select_emit` (24 workers a row, each taking every 24th chunk and
touching only its kept blocks: cache rows of their 4 tokens from token_slot_table, four blocks' loads ahead of their
stores; ties at the threshold kept in index order) write the attention's cache rows [B, 2051] directly
(`hardware_backend/hpu/qsa_select.py`, `QSAIndexer.decode_step(token_slot_table=...)`, `qsa_backend.decode_attend(slots)`).
A row of <= 512 groups (<= 2K tokens) keeps all blocks without a threshold. `qsa_select_probe.py` (vs the torch path,
also --ties; device us a layer threshold + emit at the 8192-block table): 1 row 2000 / 8192 groups 8 + 7 / 19 + 9,
8 rows 8 + 24 / 20 + 40, rows <= 512 groups ~2 + 2; the torch path ~99 us (1 row) / ~119 us (8 rows) regardless of
length. Emit at 8 long rows is bound by its six scalar meta loads a chunk. Served (dev): device 8.32 / 11.33 /
15.46 ms a step, gen sampled 95.6 / 300.3 / 460.0, greedy 107.1 / 312.2 / 469.8 tok/s. Native lib
/data/qwen4/native-qsa/lib, recipe caches recipes-qsa / recipes-qsa-dev / recipes-bf16-qsa. TPC traps: `half` is a
type name; `x &= ~(1u << n)` with a runtime n crashed tpc-clang's backend (rotl) - clear the lowest bit with x &= x - 1.
Gate (full card profile, module 0, gate-cd9f985004): reference top-1 30/32, top-5 4.72; GSM8K-400 0.848 (0.850 in the
first run); needles 64K / 250K / 1M OK (1M prefill 2016 s); features "tool result answered" sampled flake 1 of 1;
vision answered '红色' for the 2880x1800 red image (greedy; its first token, from the unchanged prefill, is a 0.13
near-tie between '<think>' and ' red'). The first gate run aborted recording the 1M decode program: that table's score
width (262160) is not a multiple of 64 and the op's check threw inside the Rust replay ("Rust cannot catch foreign
exceptions"); widths are free since cd9f985004. Probe at the 1M width: 1 row 70000 groups 205 vs 546 us wall a layer,
262145 groups 579 vs 560 (one core bisects the whole row).

## DeepSeek-V4.1-Flash (parked)

See `DSV41.md` (`dsv41_serve.sh`, `profiles/dsv41-1017-*.env`) and `aot/` for the earlier spec-driven AOT.
