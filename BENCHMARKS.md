# Benchmark performance (historical Gaudi2 measurements)

> **Read this first.** These are historical measurements collected on the
> original development host (`8x Intel Gaudi2`, SynapseAI `1.24.1-482`,
> Python 3.12, Habana PyTorch bridge, November–December 2026). The hardware
> has been retired and the numbers have not been re-validated since
> 2026-12-09. They are not from a standardized cross-framework benchmark and
> should not be treated as current guarantees. Conditions and full working
> notes live in [`devtools/hpu/README.md`](devtools/hpu/README.md) and
> [`docs/docs/hardware-platforms/gaudi-hpus.mdx`](docs/docs/hardware-platforms/gaudi-hpus.mdx).

## Headline results

| Model / workload | Context | Hardware and configuration | Measured result |
| --- | --- | --- | --- |
| **Qwen4-35B-A3B**, decode | 32K dev profile (production profile: 1M) | 1x Gaudi2, FP8 experts + FP8 KV, 32K request-table dev build, greedy | **107.1 tok/s** at 1 stream; **312.2 tok/s** at 4 streams; **469.8 tok/s** at 8 streams |
| **Qwen4-35B-A3B**, prefill | 1M (1,048,576) | 1x Gaudi2, FP8 card profile, AOT recipes | 8K-token prompt **0.98 s**; 20K **3.06 s**; cold 128K **24.8 s**; cached 337K-token turn first token **0.21 s** |
| **Qwen3.8-27B**, aggregate decode | 128K (131,072) | 3x Gaudi2 behind `sgl-model-gateway` (`cache_aware`) | 16 streams **665 tok/s**; 64 streams **1,659 tok/s**; 256 streams **3,607 tok/s** |
| **Qwen3.8-27B**, prefix cache | 128K (131,072) | 3 cards (0-2), 23K-token multi-turn workload | **23/23** follow-ups reused prefix; **99.2%** prompt tokens cached; TTFT **0.18 s** vs ~5-10 s cold |
| **DeepSeek-V4.1-Flash**, decode | 1M (1,048,576) | 4x Gaudi2, TP2 x PP2, greedy | **13.9-14.3 ms/token** single-stream; **96.3 tok/s** at 2 streams; **130.3 tok/s** at 4 streams |
| **DeepSeek-V4.1-Flash**, multi-replica | 1M (1,048,576) | 8x Gaudi2 (2 replicas of the 4-card deployment) | **115.4 tok/s** per replica at 4 streams; **230.8 tok/s** aggregate |
| **MiniMax-H3 Ref2VA**, 5 s 1344x768, 50 steps | n/a (video; 46,080-row sequence) | 6x Gaudi2 (TP6) | **326.3 s** every step -> **114.1 s** with Spectrum; denoise **3.0x** faster |

## Qwen4-35B-A3B on one Gaudi2 card

The production-shaped profile uses FP8 routed experts, FP8 KV cache and a
1M-token context with a 3M-token KV pool. Decode figures below are from the
32K-request-table development twin (`qwen4-35b-a3b-abliterated-fp8-dev`), which
uses the same checkpoint, weights, FP8 KV and decode programs.

| Metric | 1 stream | 4 streams | 8 streams |
| --- | --- | --- | --- |
| Decode, greedy (`qwen4_speed.sh`) | **107.1 tok/s** | **312.2 tok/s** | **469.8 tok/s** |
| Decode, checkpoint sampling | 95.6 tok/s | 300.3 tok/s | 460.0 tok/s |
| Sampled device program time per step | 8.32 ms | 11.33 ms | 15.46 ms |

Decode optimization progression across successive single-card configurations
(abliterated checkpoint, greedy where noted): from **2.0 tok/s** with fully eager layers
(2026-12-04) to **15.7 ms/token (~64 tok/s)** with replayed compiled decode
graphs, then to **107.1 tok/s** after FP8 experts/KV and the native
hyper-connection, GDN, MoE-router, QSA-selection and fused-kernel work.

Prefill and long-context results with the AOT prefill/decode recipes (2026-12-09):

| Workload | Latency |
| --- | --- |
| 8K-token prompt | **0.98 s** (1.40 s before the AOT prefill recipes) |
| 20K-token prompt | **3.06 s** (4.06 s before) |
| 128K-token prompt, cold | **24.8 s** |
| 256K-token prompt, cold | **57 s** (was 105 s) |
| 337K-token chat, cold | **85 s** (was 164 s) |
| 337K-token chat, cached turn | **0.21 s** to first token |

Quality/coverage checks reported with the FP8 card profile: GSM8K-400
**0.848**, reference prompts matching the previous build on final-answer
checks (115/116 vs 114-115/116), and needle-in-a-haystack searches found at
**64K / 250K / 1M** tokens. See the Qwen4 sections of
[`devtools/hpu/README.md`](devtools/hpu/README.md) for the complete conditions,
gate history and measurements that were tried and dropped.

## Qwen3.8-27B on Gaudi2

### Aggregate serving through the gateway

On 3 Gaudi2 cards behind `sgl-model-gateway` with the `cache_aware` policy
(`serve_agg_bench.py`, 3-card fleet):

| Concurrent streams | Aggregate decode |
| --- | --- |
| 16 | **665 tok/s** |
| 64 | **1,659 tok/s** |
| 256 | **3,607 tok/s** (run with `--balance-abs-threshold 8`) |

Prefix-aware routing on cards 0-2 reused the prefix of **23 of 23** follow-up
requests in a 23K-token multi-turn workload (**99.2%** of prompt tokens
cached), reducing TTFT to **0.18 s** from roughly **5-10 s** cold;
`round_robin` on the same cards reused 9 of 15 (59.7%, 2.61 s).

### Tiered KV cache: HBM + host RAM + disk

One-card tiered KV cache (`--hicache-size 64`: 614K tokens and 300 GDN states
in host RAM, 400 GB disk tier; measured 2026-11-16):

| Prompt | Cold recompute | HBM hit | Host-RAM hit | Disk hit (after restart) |
| --- | --- | --- | --- | --- |
| 40K tokens | 9.76 s | **0.64 s** | **0.85 s** | **1.93 s** |
| 100K tokens | 33.10 s | **1.13 s** | **1.58 s** | **3.63 s** |

All cache hits reproduced the HBM hit's greedy text and token logprobs exactly
(max difference 0). With tiers, **40 of 40** distinct 20K-token conversations
survived a revisit (median revisit TTFT **0.59 s**), versus **13 of 40** with the
radix cache alone. Aggregate decode was unchanged by the tiers: **518 / 1,240 /
1,879 tok/s** at 16 / 64 / 256 streams. Full details are in the Qwen3.8 section
of [`devtools/hpu/README.md`](devtools/hpu/README.md).

## DeepSeek-V4.1-Flash on Gaudi2

Measured on the TP2 x PP2 four-card deployment (`--tp 2 --pp-size 2`, greedy,
200-token prompts and outputs) with the replay/native decode path:

| Configuration | 1 stream | 2 streams | 4 streams |
| --- | --- | --- | --- |
| TP2 x PP2, single-batch decode | 14.2-14.3 ms/token | 88.5 tok/s | 115.6 tok/s |
| Plus `SGLANG_HPU_DSV41_SWA_STORE_AFTER_STEP=1` and 2048 search floor | **13.9 ms/token** | **96.3 tok/s** | **130.3 tok/s** |
| Sampled requests (T=0.7, top-p 0.95, top-k 50), with in-step sampling | **14.8 ms/token** | - | **128.3 tok/s** |

Other measured configurations:

- **8 cards (two replicas):** 115.4 tok/s per replica at 4 streams,
  **230.8 tok/s** aggregate.
- **Prefill/decode split on four cards** with native router rows and native
  RMS norm: **14.3 ms/token**, **112.7 tok/s** at 2 streams and **148.9 tok/s**
  at 4 streams; the four-stream step stayed at **25.9 ms** while an 8K prompt
  was prefilled beside it.
- **Six concurrent streams** (`--max-running-requests 6` with wider bridge
  exchanges): **125.2 tok/s** total.
- **Single-card DP-X expert cache:** exact plain decode reached **~47 tok/s**
  (21.3-21.4 ms/token) in the later one-card experiments; see
  `python/sglang/srt/hardware_backend/hpu/dsv4/SERVING_PERFORMANCE.md` for
  the full progression and quality/perplexity checks.

## MiniMax-H3 diffusion on Gaudi2

MiniMax-H3 Ref2VA (video + audio from reference material, BF16 TP6 on
modules 2-7) measured with 5 s 1344x768 clips, 50 steps, one 1024x1024 image
reference (46080 rows):

| Configuration | Request latency |
| --- | --- |
| Every denoise step (`enable_spectrum: false`) | **326.3 s** |
| Default Spectrum step skipping (`H3_SPECTRUM=11,5,1.0`) | **114.1 s** (2.9x end-to-end; 16 of 49 forwards; denoise 3.0x faster) |

Other measured requests with Spectrum: 1 s clip **54.1 s**; 15 s clip
**642.7 s**; 9 s audio reference **84.2 s**; 5 s reference-video V2V
**308.4 s**. Spectrum vs every step measured PSNR **25.9 dB** / SSIM **0.866**
on the reference prompt; the trade-offs in motion and audio fidelity are
documented alongside the measurements in
[`devtools/hpu/README.md`](devtools/hpu/README.md).

## Reproducing and reading the measurements

- Launch profiles and exact environment flags:
  [`devtools/hpu/profiles/`](devtools/hpu/profiles/)
- Serving, profiling and benchmark notes:
  [`devtools/hpu/README.md`](devtools/hpu/README.md)
- DeepSeek-V4.1 serving and optimization log:
  [`python/sglang/srt/hardware_backend/hpu/dsv4/SERVING_PERFORMANCE.md`](python/sglang/srt/hardware_backend/hpu/dsv4/SERVING_PERFORMANCE.md)
- Gaudi docs page: [`docs/docs/hardware-platforms/gaudi-hpus.mdx`](docs/docs/hardware-platforms/gaudi-hpus.mdx)

All numbers above are historical snapshots. Because the Gaudi2 hardware and
matching SynapseAI environment are no longer available to the maintainer,
community reproduction and fresh measurements on equivalent hardware are
welcome.
