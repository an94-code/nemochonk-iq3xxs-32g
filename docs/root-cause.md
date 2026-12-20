# Root-cause chain

This document records *why* the two problems existed and what evidence pinned them down. It refers to code locations in `engine/src/nemochonk/nc_kquant_kernels.cu` at PR #10138 head `5f988b2` (line numbers before the patches unless noted).

## Problem 1 — IQ3_XXS output was garbage (correctness)

**Symptom.** The Heretic `IQ3_XXS` GGUF loads successfully on the PR #10138 engine (99.5 s, vram_experts 12244/14336 = 85.4%), but 3/3 replies were garbage:
- `1+1=?` T=0 → `)#1.1.1.1.1…` (128 tokens, length)
- `What is 1+1?` T=0.7 → `correl-1.5.6-5.1.2.6-3.0.4…`
- `Say hello` T=1.0 → unrelated Swedish text

The same engine answered correctly on `Q3_K_M` (load 123.3 s, `1 + 1 = 2`), so the engine and the sampling/serving path were fine. The same `IQ3_XXS` file on **llama.cpp b13526** answered 4/4 normally (`1 + 1 = 2`, `Hello! How can I help you today?`, 2532-token → `42`) — so the model file was fine.

**Root cause.** `launch_dequant_t()` (in `nc_kquant_kernels.cu`) handled only `Q8_0 / Q4_K / Q6_K / Q5_K / Q3_K` and **silently did nothing for IQ types**. The prefill path (`M > 6`) calls `nc_kquant_linear()` → `launch_dequant_t()` → `cublasGemmEx`; with the dequant buffer left stale/empty, the dense IQ weights produced wrong values, and the model degenerated.

Two related facts:
- In `5f988b2`, the *decode* `warp_dot_iq3xxs` path already existed (all 10 IQ warp_dot kernels are present). The missing piece was specifically the **dequant kernel used by the `M > 6` prefill path** (`launch_dequant_t`).
- `@Haoduo9`'s patches (#7873838818/#7874242578) covered `IQ2_XS/IQ2_S/IQ3_S` dequant but not `IQ3_XXS`; that inspired adding the whole IQ family.

**Fix (patch 00, iqfix).** Add `k_dequant_iq2xs`, `k_dequant_iq2s`, `k_dequant_iq3xxs`, `k_dequant_iq3s` to `launch_dequant_t()`; add `nc_dequant_t_supports()`; and for `M > 6` with an unsupported type, fall back to chunked GEMV instead of feeding an empty dequant buffer to cuBLAS.

**Verification.** Same GGUF, same dual GPU, same prompt set: after iqfix, 3/3 correct (`2`, `Hello! How can I help you today?`, `42`), later 32K 4/4 (`2`, `Hello…`, `42`, `7319`). Unit tests: `K-Quant IQ3_XXS CUDA(M=1/4/6/16) min_cos=0.9999906` (threshold 0.999).

## Problem 2 — IQ3_XXS decode was ~half the speed of Q3_K_M (performance)

**Symptom.** With iqfix, 32K server runs gave decode ~15.5–18 tok/s (24K prompt: 17.97). A `Q3_K_M` run on the same 32K config gave 16–33 tok/s (24K: 33.03), i.e. roughly 1.5–2× faster even though it kept fewer experts resident (64.7% vs 84.6%).

**What was ruled out.**
- **Not disk**: from 32K to 1M, every request-period read delta was +0 GiB (all 4 requests, all levels); the only read is 36.128 GiB at load (the whole model once).
- **Not host/CPU**: `NC_PROF_HOST=1` at 32K showed per token wall 54.2/55.7 ms, of which **router wait 38.1/39.8 ms (~70%)**, dispatch 1.36 ms, **CPU experts wait 3.9/4.2 ms (~7%)**, and `gpu busy at cpu done` only 12%/11% — the host is mostly blocked on GPU events, and the GPU is still busy in ~88–89% of layers when the CPU experts finish.
- **Not a missing IQ GEMV kernel**: all IQ `warp_dot_*` kernels already existed in `5f988b2`; PR #125 (RubenTorney) is fully present in `5f988b2` and does **not** touch GPU decode `warp_dot_iq*` (it adds CPU AVX2 IQ kernels and sm_80+ TC prefill).
- **Not prefill**: prefill (`M > 6`) goes through dequant → cuBLAS and is roughly on par with Q3_K_M (24,037-token pp: IQ 670 tok/s vs Q3 683 tok/s before C1/C2/C4). Decode (`M = 1`) never goes through cuBLAS; it is kernel-bound.

**Root cause (structure).** In `warp_dot_iq3xxs` (line ~541 in `5f988b2`, now ~541 in C1):
- per superblock, per row, per lane: 2 grid lookups from `__constant__ c_iq3xxs_grid[256]` (1 KB) + 1 `__constant__` signs lookup `c_ksigns_iq2xs[128]` + 2× `iq_pack4_signed` scalar sign loops + 2 dp4a + 1 fmaf;
- the constant-bank lookups are indexed by weight bytes, so they diverge across the warp and serialize (up to 32 addresses per warp per lookup), and there is only **1 superblock per warp iteration**;
- by contrast `warp_dot_q3k` (line ~339) has **0 LUT lookups**, does **2 superblocks per warp iteration** (16 lanes per superblock), and its integer bit ops are branchless.
- Quantized experts of Heretic IQ3_XXS are **IQ3_XXS** (type 18 × 28 layers = 90.2 B elements; MXFP4 appears only in the `blk.40` MTP head), so the per-token decode calls the slow kernel ~280 times. Structural ratio 2–4×, consistent with the observed ~1.5–2× end-to-end gap.

**Patches that addressed it:**
1. **C1 (patch 01)**: remove the scalar sign-pack loop (SWAR) and the signs constant lookup (popcount parity) — bit-exact, `tg +9.5% / +12.3%` at 32K bench (with iqfix baseline as reference). This also slightly improved pp via the dequant path.
2. **C2 (patch 02)**: stage the IQ3_XXS grid (1 KB) into `__shared__` at the start of the 4 decode kernels and read it from shared; this eliminates the divergent constant-bank serialization. `tg`: 2532 18.64 → 24.40 (+30.9%), 24037 18.96 → 23.53 (+24.1%). IQ3_S left untouched (see `docs/not-taken.md`, PR #1424 sm_86 caution).
3. **C4 (patch 04)**: the same staging for grouped/TC prefill kernels (`k_kquant_moe_w1_grouped`, `w2_grouped`, `w1_grouped_tc`, `w2_grouped_tc`, via `kqtc_decode32`/`kqtc_gemm_tile`). `pp`: 2532 741.88 → 844.32 (+13.8%), 24037 759.66 → 867.30 (+14.2%); decode kernels untouched.

**Abandoned C3.** A rewrite of `warp_dot_iq3xxs` to Q3_K-style granularity (16 lanes/superblock, 2 superblocks per warp iteration, 4 grid entries/16 weights per lane) passed unit tests (cos unchanged) but was flat-to-slightly-slower at 32K bench vs C2 (tg 22.87/22.93 in run 1, 23.90/23.25 in run 2, vs C2 24.40/23.53 and rerun 23.38/23.60). Keeping C2 was the decision; the patch is in `patches/abandoned/`.

## Mixed-GPU note (two GPUs, no P2P)

- 4080 Laptop (sm_89) uses the TC grouped prefill kernels (`kq_tc_type` includes `IQ3_XXS`; `nc_kquant_grouped_tc_supported` true on sm_80+); 2080Ti (sm_75) uses the dp4a grouped kernels. C4 stages the grid in **both** paths.
- No P2P (`P2P=0` in the logs); expert placement and host-RAM offload is managed by the engine (`vram_experts` in the logs). MemAvail is tight throughout (minimum 0.065–0.39 GB on this 32 GB box).
