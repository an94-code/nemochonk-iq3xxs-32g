# Patch-by-patch: what it does, what it gained, where the risk is

All four patches touch `engine/src/nemochonk/nc_kquant_kernels.cu` and apply in order on `5f988b2` (LF endings). The hash after each step is in `patches/README.md`. Build reference: MSVC 19.44, CUDA 13.0.48, `-DCMAKE_CUDA_ARCHITECTURES=75;89`, Ninja Release.

| patch | scope | correctness check | measured gain | risk / limits |
|---|---|---|---|---|
| 00 iqfix | IQ dequant (prefill `M>6`) + chunked GEMV fallback | `nc_unit_test` IQ3_XXS cos 0.9999906; same-file 3-shot goes from garbage to all correct; 4-shot 32K later all correct | fixes garbage; also removes silent no-op for future types | adds 4 dequant kernels (~216 lines); no measured speed win by itself on the 32K bench (baseline = iqfix build) |
| 01 C1 | `iq_pack4_signed` → SWAR; 8 sign-table lookups → popcount helper | bit-exact 69,632 grid×sign combos 0 mismatch; sign table 128/128; IQ3_XXS/IQ3_S cos unchanged | 32K bench tg 2532 17.03→18.64 (+9.5%), 24037 16.88→18.96 (+12.3%); pp also +17–18% | touches all IQ types (IQ2/IQ3) through the shared helper, not only IQ3_XXS; verified by exhaustive pre-check + unit tests. No numerical change expected (grid bytes never 0 — checked on all 5 IQ grids). |
| 02 C2 | IQ3_XXS grid LUT `__constant__` → `__shared__` in 4 decode kernels + `warp_dot_dispatch` optional pointer | IQ3_XXS cos 0.9999906, IQ3_S cos 0.9999902 (untouched); TC grouped parity tests pass | 32K bench tg 2532 18.64→24.40 (+30.9%), 24037 18.96→23.53 (+24.1%); pp flat within noise | **IQ3_XXS only** by design: PR #1424 reports sm_86 regressions (−3–13%) when the same class of change is applied to IQ3_S; we did not touch IQ3_S. Costs 1 KB shared per block in the 4 decode kernels (no occupancy issue observed). |
| 04 C4 | same grid staging in dp4a grouped (`w1_grouped`, `w2_grouped`) and TC grouped (`w1_grouped_tc`, `w2_grouped_tc` via `kqtc_decode32`/`kqtc_gemm_tile`) | IQ3_XXS cos unchanged, IQ3_S unchanged, TC grouped IQ3_XXS T=100 parity passes | 32K bench pp 2532 741.88→844.32 (+13.8%), 24037 759.66→867.30 (+14.2%) (vs same-day C2 rerun); tg flat (decode kernels byte-identical) | +1 KB shared in TC kernels (21.5 KB → 22.5 KB, still fine for 2 blocks/SM on sm_89); sm_75 does not run TC kernels (compiled out by `nc_kquant_grouped_tc_supported`), but the dp4a grouped path is staged for sm_75 as well. |
| — C3 (abandoned) | rewrite `warp_dot_iq3xxs` to 16 lanes/superblock, 2 superblocks/iteration | IQ3_XXS cos 0.9999906 (same as C2) | **none**: 32K bench tg 22.87/22.93 (run 1), 23.90/23.25 (run 2) vs C2 24.40/23.53; pp also slightly lower | not kept. Likely register pressure (4 weight u32 per row vs 2) and the fact that after C1+C2 the LUT/sign overhead is gone. Patch kept in `patches/abandoned/` for the record. |

## Combined effect (32K `--bench`, mtp0, temp0, repeats 3)

| metric | iqfix baseline | C1 | C2 | C4 | C4 vs baseline |
|---|---:|---:|---:|---:|---:|
| tg 2532 (tok/s) | 17.03 | 18.64 | 24.40 | 23.36 (rerun 23.01) | **+37% (~+39% on rerun)** |
| tg 24037 (tok/s) | 16.88 | 18.96 | 23.53 | 23.78 (rerun 22.96) | **+41% (~+36%)** |
| pp 2532 (tok/s) | 627.66 | 743.91 | 734.63 | 841.87 (rerun 844.32) | **+34%** |
| pp 24037 (tok/s) | 644.92 | 758.57 | 764.02 | 869.33 (rerun 867.30) | **+35%** |

With MTP depth 4 (same 32K bench): C2+d4 tg 2532 **39.39** (65.2% accept), tg 24037 **34.32** (59.2%). C1+d4 was 37.69 / 34.33; baseline+d4 33.42 / 30.47.
At 1M + MTP d4 + cuda-graph1 + elastic1 + kv q4_0: C2+d4 tg 2532 36.52, tg 24037 **38.51**; C1+d4 36.38 / 34.17.

## Notes on the numbers

- The **baseline** in this repo is `5f988b2 + iqfix` (the iqfix build, exe sha `08B30B4B…4646BD45`), because raw `5f988b2` produced garbage on IQ3_XXS and could not be benchmarked meaningfully. Raw `5f988b2` exe sha `46F9613C…3DEEBF1` was only used for the garbled-output reproduction and is not included in the bench tables.
- Bench tg varies ±5% between same-day runs (the first repeat of each arm is cold). C2 and C4 have byte-identical decode kernels, so their tg difference is measurement noise; the reruns are included.
- MTP d4 at 1M/C2 has only 3 shots per prompt and a wide spread (24037: 38.51/37.71/40.79) — treat +12.7% as noisy but positive.
- C2+C4 gains are smaller when stacked with MTP (the two speedups overlap): at 32K + d4, C1→C2 is +4.5% (2532) / flat (24037); at 1M + d4, C1→C2 is +0.4% (2532) / +12.7% (24037).
