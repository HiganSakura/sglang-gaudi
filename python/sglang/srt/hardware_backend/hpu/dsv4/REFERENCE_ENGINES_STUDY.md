# DeepSeek-V4.1-Flash on one card: what Strata, Project Maya and Avalon do, and what the community measures

Written 2026-11-08/09 from the local checkouts (`~/src/Strata` 9f7d977, `~/src/project-maya` c4effee v1.1.55,
`~/src/Avalon` 483bc9c) and the public issue threads named below. Every number is quoted from a source; nothing here
was measured by us except the last section. Companion to `SERVING_PERFORMANCE.md` ("two-bit experts") and
`DEEPINFER_STUDY.md`.

## 1. Community reports: DeepSeek-V4.1-Flash on one card

From Project Maya's README speed table (users' `--bench`: three greedy 256-token answers; prefill an 8K prompt) and the
issue threads behind the rows. **Only single-card rows**, plus the two Strata reports.

| Card (VRAM) | Host RAM | Engine, model | Decode | Prefill | Source |
| --- | ---: | --- | ---: | ---: | --- |
| RTX 6000D 85 GB | 251 GB, TR PRO 9965WX 24c | Maya v1.1.25, **EXL3 2.9 bpw**, 512K ctx, `--dspark on`; 4,323 of 15,744 experts in VRAM (73 GB), 11,421 on the CPU lane (147 GB RAM, 24 threads) | **89.3 tok/s** (96.9 / 67.5 / 103.6) | 1,687 at 8.6K; 2,836 at 33K | mw00/project-maya#423 |
| RTX PRO 6000 Blackwell 96 GB | 253 GB, 9950X3D 16c | Maya v1.1.43/53, **Maya-S** (experts IQ2_XXS/IQ3_XXS, first/last 4 layers IQ2_S/IQ3_S, dense Q8_0), 256K ctx, DSpark (68% drafts accepted); 7,622 experts in VRAM (87.3 GB), 8,122 on the CPU lane (89 GB pinned RAM) | **72.3 tok/s** (70.1 / 57.3 / 89.4); 71.9 on v1.1.53 | 594 at 2K, 1,757 at 8K | #737 |
| same box, **UD-Q8_K_XL** (the original MXFP4 experts) | | 4,259 experts in VRAM, 216 GB CPU lane (pin failed, staging), DSpark 72% | 29.8 tok/s | 259 / 888 | #737 |
| 1x A100-SXM4 80 GB | 1 TB | Maya v1.1.34, Maya-S, 1M ctx | 60.2 tok/s | 241 | #594 |
| RTX 4090 24 GB | 192 GB DDR5, 9950X3D | Maya v1.1.27, **Maya-XS** (experts ~1.6 bit, own 2-bit drafter), 64K | 44.1 tok/s | 539 | #503 |
| 1x L40S 48 GB (vGPU) | 504 GB | Maya v1.1.32, UD-Q8_K_XL, 256K | 43.2 tok/s | 1,862 (174K) | #577 |
| Radeon 8065S (Strix Halo, 192 GB unified) | - | Maya v1.1.37, abliterated Mix-128G, DSpark | 43.2 tok/s | 453 | #663 |
| RTX 4090 48 GB (modded) | 128 GB, i9-13900K | **Strata** 0.1.49.1 / 0.2.7, ISTA-DASLab 2.00 bpw, `--dspark on --dspark-conf 0.65` (auto had chosen off: 16-22 tok/s) | 40.2 tok/s (64-token answers); 0.2.7 with `--experts 5`: 45.3 (64-tok) / 40.5 (256-tok); a real session of 786 requests: weighted mean 33.3, median 32.5, P90 40.9 | 615 at 4.6K; 960 at 4K, ~1,947 at 32K | Niko1221/Strata#3935 |
| RTX 3090 24 GB | 125 GB, Ryzen 5600X | Maya PR #476, Maya-XS, DSpark on: the one-GPU path | 12.9 -> **27.8 tok/s** (64K); after a 256K prompt 15.9 -> 26.1 | 563 / 1158 / 1417 (8K/128K/256K), unchanged | mw00/project-maya#476 |
| 1x Radeon AI PRO R9700 32 GB | 125 GB (p620) | Strata, ISTA 2.25 bpw, frozen profile, `--experts 5` | 15.2 tok/s (13.1 with 6 experts) | - | `src/dsv41/ds4_experts_rule.hpp` comment |
| RTX 5070 12 GB / RTX 3060 12 GB | 64 / 46 GB | Strata, ISTA 2.00 bpw | 4.7 / 8-10 tok/s | 121-231 / 149 | `docs/DEEPSEEK41.md` |
| RX 7900 XTX 24 GB | 63 GB | Maya v1.1.46, Maya-XS, DSpark | 18.4 tok/s | 395 | #757 |

Reading: **a single 85-96 GB card with ~250 GB of host RAM runs this model at 60-89 tok/s** (Maya, with DSpark and
roughly half of the experts resident). Strata's single-card numbers are lower (its single R9700 at 2.25 bpw: 13-15
tok/s; a 48 GB 4090: 33-45). Avalon has no DeepSeek engine (Qwen3.8-Flash-Next only; its hosted-MoE design is what
`SERVING_PERFORMANCE.md` section 5 ported).

**Quality remarks in the reports.** None of the speed threads measures answer quality. #423 notes "occasional
thinking loops and automatic session interruptions" on EXL3 2.9 bpw. Maya's model card: Maya-S picks the original's
next token 92.6% of the time; Maya-XS unstated. Strata's own harness (4,995 positions): 2.25 bpw KL 0.107 / ppl +7.3%,
2.00 bpw KL 0.170 / +15.5%, IQ1_M KL 0.217 / +21% (prose +53%); the ISTA-DAS Coder (half the experts) KL 0.397.

## 2. What each engine does (from the code)

### Strata, `src/dsv41` (ported from Maya's `maya-ds4`, MIT)

- **Experts the card does not hold are computed, never dropped.** The CPU lane (AVX-512 / AVX2 IQ2 kernels,
  `ds4_iq_cpu.cpp`) reads the pack in place or from a RAM store (`ds4_store.hpp`: an arena of whole-expert slots,
  O_DIRECT reads, LRU/LFU, registered with the GPU so the device can read a slot over PCIe zero-copy). `ds4_pcie.hpp`
  splits a row's misses between the CPU lane and PCIe streaming "so the two lanes finish together", from measured
  per-expert costs.
- **Lossy levers are small and chosen:** `experts_per_word` = top-5 (drop the lightest routed expert, renormalise;
  measured KL 0.030 against six, +16% decode on one R9700, +4% on four); the route tail skip (a missed expert every
  token of a verify window ranks 7th or lower is not computed: KL 0.003-0.006, ppl x1.005-1.011);
  `DS4_DISK_SKIP_W` (skip a light expert that is cold on disk, auto on/off).
- **DSpark** (`ds4_main.cpp:284`, `round()`): drafts are verified only while each draft's confidence >= `--dspark-conf`
  and the running product >= the cumulative floor (DeepInfer's rule; 0.5 default on RDNA4 only). It shortens the
  verified window; the ids do not change. The verify window groups by expert: one expert's blob read once for all
  the rows that picked it (`EXPERTDEC.md`: "group g is one expert's blob, its entries are the window's rows").
- **Lookahead** (`ds4_model.cu:1324`): while layer L runs, the next layer's gate on L's FFN input guesses L+1's picks
  and the store prefetches them. Prefetch only; "62% of the guesses are right", 4.5 against 4.7 tok/s - not kept
  for the RAM store.
- **Frozen hot-expert profile** shipped in the pack (`data/dsv41/profile-2.25.bin`, `--profile-readonly`).
- **Weights:** ISTA-DASLab GSQ-RCO GGUF (IQ1_M 1.75 / IQ2_XXS 2.00 / IQ2_XS 2.25 bpw): calibrated, rotated codebook
  quants; experts on the GPU decode through `native_expert_grouped` / EXPDEC (shared-memory staged, bitwise the
  default kernels, captured into a CUDA graph).

### Project Maya, `src/ds4` (v1.1.55)

- The origin of the above. The single-GPU numbers rest on **PR #476 (v1.1.28, "~2x decode on one GPU when the
  experts fit in RAM but not in VRAM")**: the CPU lane's RAM copies are pinned and mapped
  (`cudaHostRegisterPortable | Mapped`), a streamed expert is pulled by the GPU straight from its RAM copy ("crosses
  the memory once instead of three times"), **verify windows stream too** (before, "with DSpark nearly every non-VRAM
  expert went to the CPU while the GPU waited"), and streamed experts **land in the layer's "recent" VRAM slots** (VRAM
  hit rate 0.41 -> 0.48). The host publishes a pull's picks and waits on a `seq` the device sets once it pulled them;
  the stream cost is timed on the device clock. Opt-ins: `MAYA_DS4_RAM_SKIP_W` (skip light non-VRAM experts: 27.8 ->
  33.3 / 39.7 tok/s at 0.10 / 0.14, "changes the answers", mean |log ppl ratio| 0.117 / 0.153 against 0.073 between
  two exact runs), `MAYA_DS4_PIN_BY_NEED`.
- v1.1.21: **layers whose experts are all in GPU memory skip the host** (no mailbox, no wait): +9% on Strix Halo.
- **Maya quants** (`docs/MODELS.md`): DeepSeek Maya-S 340 GB (experts 2-3 bits, 92.6% same top token), Maya-XS 277 GB
  (~1.6-bit experts with its own 2-bit drafter; v2 "12% closer, 20% faster"). The GLM Maya-S/M/L rows people quote
  (81 tok/s on an RTX PRO 6000, 61 on an H100) are **GLM-5.3-Flash**, not DeepSeek.
- **Expert profile refresh** (`docs/DS4_PROFILE_REFRESH.md`): re-blending the startup placement raised a 3-GPU AMD box
  from 11.3 to 18.0 tok/s and the first-response VRAM hit rate from 42% to 76%. Placement, not weights.
- Drafting: DSpark; DFlash2 on GLM. `STAT` lines expose `draft_ms`, `verify_ms`, acceptance.

### Avalon (llama.cpp fork, Qwen3.8-Flash-Next only)

- Hosted MoE: "the GPU keeps each MoE block, computes the cached experts while the CPU computes the missing ones, and
  moves one or two missing experts to the GPU when that finishes sooner (all inside the HIP graph)"; a RAM arena of
  registered slots; PREGATE next-layer prediction (off by default, +3-5%); MTP with a cut head sharing the expert
  cache; fused kernels ("a linear-attention layer went from 53 to 39 launches").
- Numbers (its README, RX 7900 XT, 64 GB RAM): 66 tok/s no MTP, 98 with; against Strata on the same box 51 / 68.
  One rented RTX 4090: 142 tok/s with MTP (Strata 141). Reported: R9700 86.6 with MTP (Strata 31).

## 3. Why the single big card is 3-4x faster than ours

The same model on comparable memory: Maya on an RTX PRO 6000 (96 GB, 1.8 TB/s) with 7,622 experts resident and
8,122 on the CPU lane decodes at 13.8 ms a token with DSpark at 68% acceptance - a **whole speculative round in about
50 ms**. Ours (one Gaudi2, 96 GB, 2.4 TB/s, 805 GB RAM, 158 cores), measured 2026-11-08 with barriers, two-bit
experts, 120 held a layer (4,800 of 15,360), top-5, every miss hosted, 4.3-4.7 accepted a round:

| Phase of one DSpark round (6 drafts) | ms | What it is |
| --- | ---: | --- |
| draft (3 stages, compiled program) | 24-27 | the 128-expert draft MoE: model work is a few ms; the rest is program entry and eager glue |
| verify (6 rows, the step program) | 119-136 | ~68 ms of card work for 6 rows at 4-bit (experts 23, sparse attention 23, GEMMs 19), the in-graph host lane waits, ~13 ms program entry (Dynamo lookup 3, recipe launch 10), ~20 ms of host prelude |
| accept | 3.5 | |
| commit (the draft's KV write) | 24-31 | `CommitKvProj` + three per-stage `set_swa_key_buffer_radix_fused_norm_rope`, eager |
| **round** | **175-200** | 38.8-41.1 ms a token at 4.3-4.7 accepted |

Against Maya's ~50 ms round, ~85 ms of ours is not model arithmetic (the two programs' entry and prelude, the eager
commit, the draft's glue), and the card's own verify work is ~2.5x a Blackwell's. The plain decode step tells the same
story: 17 ms of device work for 40 layers with nothing hosted (`SERVING_PERFORMANCE.md`, "30.7 ms") against a roofline
of ~1 ms, and a 13 ms program entry on top; with misses hosted the device waits for the lane ~0.3-0.6 ms a layer plus
~6 ms a token of publish/wait kernels, and the step is 42-45 ms, device-bound (py-spy: the host's time is waiting).

What the CUDA engines have that we measured ourselves not to have:

1. **One captured graph per window, launched in microseconds.** Our step is a Dynamo `hpu_backend` program with a
   10 ms recipe launch and 3 ms of guard evaluation each call, plus eager prologue/epilogue; the TP2xPP2 deployment's
   native replay showed this stack can do 12.5 ms a token, so the cost is the path, not the hardware.
2. **Expert kernels that read each expert once a window and run near bandwidth.** Our N256 FP8 decode runs 6 verify
   rows as 6 x 6 slots with no sharing (`deepseek_v41_expert_n256.h`); EXPDEC groups a window's rows by expert.
3. **The host lane as the cheaper side.** Maya's 24-thread lane serves 11,421 experts' misses at 89 tok/s; ours
   answers a layer in 0.3-0.6 ms and the exchange alone is ~6 ms a token (`SERVING_PERFORMANCE.md`), and our verify
   computes misses per row, not per distinct expert.
4. **Placement by profile with the window frozen** - done on 2026-11-08 (`windows-q2-*.json`).
5. **Calibrated 2-bit weights** (ISTA-DASLab, Maya-S) - ours is a per-group least-squares refit (+13% against +7%).

Not a lever (measured or read): the miss rule (re-select / drop: x1.7-1.9 whichever), next-layer lookahead (prefetch
only, +0-5% for them), more experts held (160 is this card's HBM with the draft absent; 140 with it).

## 4. The order of work this implies for one Gaudi2

1. **The DSpark round's non-compute time** (~85 of 175-200 ms): the commit as a compiled program (the three stages'
   norm/rope/store in one graph), the draft's and verify's entry (the AOT step seam, `aot_step.py`, or a native replay
   of the captured programs as the TP2 path does), the prelude. Expected: a round of ~110-120 ms at the same
   acceptance, **~25-28 ms a token with the x1.11 weights** - the first sound 30 ms on this card.
2. **The verify's expert decode grouped by expert** (the operator takes the window's distinct experts once), and the
   host lane's answers for a window computed per distinct expert: cuts the verify's expert and lane time by the
   window's overlap.
3. **The plain step's 17 ms of device time**: fused per-layer kernels (1Cat's "under10" program is the reference).
4. **A calibrated refit** (importance-weighted, ISTA/Maya-level): text soundness at the same speed.

## 5. Sources

- Strata: `docs/DEEPSEEK41.md`, `docs/QUANTS.md`, `docs/EXPERTDEC.md`, `docs/DETAILS.md` (tail skip rows 1049, 1500,
  1502), `docs/release-notes-0.2.4*.md`, `0.2.7.md`, `src/dsv41/ds4_experts_rule.hpp`, `ds4_main.cpp` (round, 228-345),
  `ds4_store.hpp`, `ds4_pcie.hpp`, `ds4_model.hpp/.cu` (lookahead), issue Niko1221/Strata#3935.
- Project Maya: `README.md` (speed tables), `CHANGELOG.md` (v1.1.21, v1.1.28), `docs/MODELS.md`,
  `docs/DS4_PROFILE_REFRESH.md`, `docs/ds4-draft-timing.md`, `docs/ds4-skip-unpicked.md`, PR #476, issues #423, #737,
  #594, #503, #577, #663, #757.
- Avalon: `README.md` ("What makes it fast", the comparison tables), `ggml/src/ggml-cuda/moe-cache.cu` (PREGATE).
- Ours: `SERVING_PERFORMANCE.md` sections "One card toward Avalon's structure", "DSpark verify on one card", "two-bit
  experts"; the 2026-11-08 round timing above (`~/src/ab/time_patch.py` on `dspark_worker_v2.py`).
