# patches/

All patches touch a single file: `engine/src/nemochonk/nc_kquant_kernels.cu`.
They apply **in order** on top of `Niko1221/Strata` PR #10138 head `5f988b222a662c79b8342b7a526244ac63762211` (`5f988b2`), with **LF line endings**.

## Apply order and state hashes

`sha256` of `nc_kquant_kernels.cu` after each step (verified by applying the chain to a fresh copy of the base file):

| step | file | sha256 of `nc_kquant_kernels.cu` |
|---|---|---|
| base (`5f988b2`) | — | `FEE959A19BD39EA6B6AF5307696087558E3DD32997710B4DB9075B31D75FA063` |
| iqfix | `00-iqfix-dequant.patch` | `6C3845FEA8C8694F665E3D0C98860E6310ED15D7AAB6E5DFB5B62CD2962E0DD4` |
| C1 | `01-c1-swar.patch` | `1E202CD0EA4AB19DA281193A69C4D85A43AA9C41D432DFAC6245BC24EA76AE69` |
| C2 | `02-c2-iq3xxs-grid-shared.patch` | `BE09321953623257A53BDC4004FD9C8E86985EB286B1C3062CFD72AA3E605C98` |
| C4 | `04-c4-grouped-prefill-grid-shared.patch` | `0F96B17C70B97E46CED620236D36DD6FE38A47AA7E536DB8C715187A1C2B30DD` |

C4 builds on C2 (not on C3). The base file in the upstream Git checkout may have CRLF on Windows; convert to LF before applying, and set `git config core.autocrlf false` in your working tree (see `docs/reproduce.md`).

```bash
git -c core.autocrlf=false apply patches/00-iqfix-dequant.patch
git -c core.autocrlf=false apply patches/01-c1-swar.patch
git -c core.autocrlf=false apply patches/02-c2-iq3xxs-grid-shared.patch
git -c core.autocrlf=false apply patches/04-c4-grouped-prefill-grid-shared.patch
sha256sum engine/src/nemochonk/nc_kquant_kernels.cu
# expected: 0f96b17c70b97e46ced620236d36dd6fe38a47aa7e536db8c715187a1c2b30dd
```

## What each patch changes

### 00-iqfix-dequant.patch (216 lines) — correctness
- Adds four native IQ dequant kernels to `launch_dequant_t()`: `k_dequant_iq2xs`, `k_dequant_iq2s`, `k_dequant_iq3xxs` (98 B/block), `k_dequant_iq3s`; shared `kq_store4_signed()`.
- Adds `nc_dequant_t_supports(qt)` with the synchronized list `Q8_0/Q4_K/Q6_K/Q5_K/Q3_K + IQ2_XS/IQ2_S/IQ3_XXS/IQ3_S`.
- Fallback: when `M > 6` and the type is still not supported, `nc_kquant_linear()` / `nc_kquant_linear_f32()` no longer feed an empty dequant buffer into `cublasGemmEx`; they chunk rows (≤6) through `launch_kquant_gemv_any<OutT>()`. This prevents future silent no-ops.
- **Why**: on `5f988b2`, IQ3_XXS loads but produces garbage (`)#1.1.1.1…`, unrelated Swedish, etc.) because `launch_dequant_t()` silently no-ops for IQ types.

### 01-c1-swar.patch (101 lines) — decode speed
- `iq_pack4_signed()`: scalar 4-byte sign loop → SWAR
  `m = (((signs4 & 0xF) * 0x00204081u) & 0x01010101u); return (g ^ (m * 0xFFu)) + m;`
  (grid bytes are never 0, so the per-byte +1 cannot carry into the next byte — checked across all IQ grids).
- Adds `iq_signs_iq2xs(v7) = v | ((__popc(v) & 1) << 7)` and replaces 8 `iq::c_ksigns_iq2xs[...]` lookups with it (warp_dot_iq2xxs/iq2xs/iq3xxs, dequant kernels, kqtc_decode32).
- Bit-exact: 69,632 grid×sign combinations 0 mismatch; sign table 128/128.

### 02-c2-iq3xxs-grid-shared.patch (133 lines) — decode speed
- `warp_dot_iq3xxs()` takes `const uint32_t* grid_tbl` and reads `grid_tbl[...]` instead of `__constant__ iq::c_iq3xxs_grid[...]`.
- `warp_dot_dispatch()` takes an optional `const uint32_t* iq3_grid = nullptr`; the IQ3_XXS branch passes it, or falls back to `iq::c_iq3xxs_grid` when not staged.
- Helper `kq_stage_iq3xxs_grid<QT>()` copies the 256-entry grid (1 KB) into `__shared__` and `__syncthreads()` when `QT == IQ3_XXS`.
- Stages in the 4 decode kernels before any early return: `k_kquant_gemv`, `k_kquant_moe_w1_batched`, `k_kquant_moe_w1_batched_q8`, `k_kquant_moe_w2_batched`.
- IQ3_S and all other quant types untouched.

### 04-c4-grouped-prefill-grid-shared.patch (117 lines) — prefill speed
- dp4a grouped: `k_kquant_moe_w1_grouped`, `k_kquant_moe_w2_grouped` stage the grid and pass it to `warp_dot_dispatch`.
- TC grouped: `k_kquant_moe_w1_grouped_tc`, `k_kquant_moe_w2_grouped_tc` stage it; `kqtc_gemm_tile` and `kqtc_decode32` take `const uint32_t* grid_tbl` and the IQ3_XXS branch reads the shared table.
- Decode kernels are byte-identical to C2.

## abandoned/

### abandoned/03-c3-iq3xxs-2sb-abandoned.patch (95 lines, NOT part of the chain)
- Rewrites `warp_dot_iq3xxs` to Q3_K granularity: 16 lanes per superblock, two superblocks per warp iteration, each lane 16 weights (4 grid entries, 2 sign groups, 4 dp4a).
- Passed `nc_unit_test` (IQ3_XXS cos 0.9999906, same as C2) but **32K bench vs C2 was flat-to-slightly-slower**:
  - run 1: tg 2532 22.87, tg 24037 22.93; pp 724.07 / 738.54
  - run 2: tg 2532 23.90, tg 24037 23.25; pp 720.49 / 739.26
  - C2 reference: tg 24.40 / 23.53 (rerun 23.38 / 23.60); pp 734.63 / 764.02 (rerun 741.88 / 759.66)
- Likely reason (unverified): 4 weight registers per lane per row (2×R → 4×R) and 4 activation words raise register pressure; after C1+C2 removed LUT/sign overhead, the 2-superblock granularity is no longer the bottleneck.
- Rejected per Doctor decision: keep C2 as the final decode version. Patch kept for the record only (it is written against the C2 state).

## Rejected / not included here
See `docs/not-taken.md` for `--vram-reserve-gb 0.25` (no gain on this box in the shared-LUT build), `DMTP5.strata` (not used; built-in `blk.40` MTP head), `STRATA_BF16_TC` (not used), `--promote 0` (worse), `--lookup 3` (no gain / slower on clean sessions), and shared-LUT changes for IQ3_S (not done: PR #1424 reports sm_86 regressions for IQ3_S).
