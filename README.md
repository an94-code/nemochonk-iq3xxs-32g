# nemochonk-iq3xxs-32g

Reproducible patches + measurements for **NemoChonk-Nano-95B-A7B (Heretic, `IQ3_XXS` GGUF)** on **Strata PR #10138** (`5f988b222a662c79b8342b7a526244ac63762211`), Windows, dual GPU: **RTX 4080 Laptop 12 GB (sm_89) + RTX 2080Ti 22 GB (sm_75)**, 32 GB RAM.

This is the chain that turned an unusable `IQ3_XXS` build (garbled output) into a working 1M-context configuration, and then sped it up on the GPU:
1. **iqfix** — make IQ dense dequant not a silent no-op (output goes from garbage to correct).
2. **C1** — SWAR sign-pack + popcount sign table in the IQ GEMV inner loop (`tg +9.5% / +12.3%`).
3. **C2** — move the `IQ3_XXS` grid LUT from `__constant__` to `__shared__` in the 4 decode kernels (`tg +24–31%`).
4. **C4** — stage the same 1 KB grid in the grouped / TC prefill kernels (`pp +13.5–14.9%`).

All four patches touch **one file**: `engine/src/nemochonk/nc_kquant_kernels.cu`. They apply in order on top of PR #10138 head `5f988b2`, and the resulting file hash is pinned in [`patches/README.md`](patches/README.md). The abandoned C3 experiment (2 superblocks per iteration, Q3_K-style) is kept under `patches/abandoned/` together with the reason it was dropped.

**Not packaged here:** the model weights (38.76 GB GGUF) and any engine binaries. This repo contains patches, raw logs, summaries, and docs only.

> This is an observation set from one machine, not a leaderboard and not an upstream PR. Upstream status and our comments on PR #10138 are listed below.

---

## Search terms

NemoChonk Nano 95B A7B IQ3_XXS, Strata GGUF engine, PR #10138, IQ3_XXS garbled output, IQ dequant no-op, `launch_dequant_t`, IQ GEMV slow, constant-memory LUT, shared-memory LUT, SWAR sign packing, 2× GPU without P2P, RTX 4080 Laptop + 2080Ti, Windows MSVC CUDA 13 sm_75 sm_89, 32K → 1M context, MTP depth 2/4, KV q4_0, `--elastic 1`, `--cuda-graph 1`.

---

## Final numbers (2026-12-20)

### 32K `--bench` (mtp=0, lookup=0, temp=0; pp 2532 / 24037, tg 128, 3 repeats; medians)

| build | pp 2532 | tg 2532 | pp 24037 | tg 24037 |
|---|---:|---:|---:|---:|
| iqfix baseline (`5f988b2` + iqfix) | 627.66 | 17.03 | 644.92 | 16.88 |
| C1 (SWAR) | 743.91 | 18.64 | 758.57 | 18.96 |
| C2 (decode LUT→shared) | 734.63 | 24.40 | 764.02 | 23.53 |
| **C4 (decode + grouped/TC prefill LUT→shared)** | 841.87 | **23.36** | 869.33 | **23.78** |
| C4 rerun | 844.32 | 23.01 | 867.30 | 22.96 |
| C3 (abandoned) | 724.07 | 22.87 | 738.54 | 22.93 |

C2 and C4 were each run twice on the same day: C2 `pp 734.63/741.88, tg 24.40/23.38` (2532) and `pp 764.02/759.66, tg 23.53/23.60` (24037); C4 as above. `vram_experts` = 12132/14336 (84.6%) for baseline/C1/C2/C4 at 32K.

### 32K with MTP depth 4 (same bench)

| build | pp 2532 | tg 2532 (accept) | pp 24037 | tg 24037 (accept) |
|---|---:|---:|---:|---:|
| iqfix baseline + MTP d4 | 602.77 | 33.42 (62.9%) | 619.86 | 30.47 (57.9%) |
| C1 + MTP d4 | 684.62 | 37.69 (61.4%) | 726.21 | 34.33 (56.5%) |
| C2 + MTP d4 | 704.78 | **39.39** (65.2%) | 729.60 | 34.32 (59.2%) |

### 1M with MTP depth 4 (ctx 1048576, `--cuda-graph 1 --elastic 1 --kv q4_0`; bench medians)

| build | pp 2532 | tg 2532 | pp 24037 | tg 24037 |
|---|---:|---:|---:|---:|
| C1 + MTP d4 | 660.90 | 36.38 | 679.06 | 34.17 |
| C2 + MTP d4 | 673.08 | 36.52 | 679.23 | **38.51** |

### Final acceptance (C4 = iqfix+C1+C2+C4, `--mtp 1 --mtp-depth 4 --cuda-graph 1 --elastic 1 --kv q4_0 --gpus 2`, 4 requests each, all correct)

Server-mode 4 requests: `1+1=?` (T=0), `Say hello in one sentence.` (T=1), 2532-token prompt → `17+25?`, 24,037-token prompt → secret code `7319`.

| ctx | ready | vram_experts | MemAvail load/req min | read @ready | request-period read | decode (q1/q2/q3/q4) tok/s |
|---|---:|---:|---:|---:|---:|---|
| 32K | 104.5 s | 11946/14848 (80.5%) | 0.105 / 0.282 GB | 36.128 GiB | +0 GiB | 33.11 / 31.53 / 44.13 / 28.77 |
| 1M | 104.4 s | 11829/14848 (79.7%) | 0.065 / 0.371 GB | 36.128 GiB | +0 GiB | 35.65 / 29.66 / 40.94 / 32.81 |

MTP acceptance in the final acceptance: 32K 55.4 / 51.0 / 58.8 / 40.0%; 1M 66.0 / 45.2 / 59.4 / 47.5%. Full tables (pp, hit rate, finish, MemAvail peaks) are in [`bench/README.md`](bench/README.md) and the raw logs in `bench/raw/final-accept/`.

### 32K → 1M ladder (iqfix + MTP depth 2, KV bf16)

With the iqfix build and MTP depth 2, every level up to the official 1M limit worked with **zero request-period disk reads**; the cost is resident experts and decode speed:

| ctx | vram_experts | kv_est | MemAvail load/req | decode q1/q2/q3/q4 |
|---|---:|---:|---:|---|
| 32K | 11811/14848 (79.5%) | 0.31 GiB | 0.227 / 0.373 GB | 26.99 / 29.63 / 31.82 / 25.03–26.65 |
| 64K | 11656 (78.5%) | 0.62 | 0.19 / 0.343 | 26.80 / 27.17 / 28.52 / 26.43 |
| 128K | 11337 (76.4%) | 1.25 | 0.165 / 0.555 | 22.54 / 30.79 / 32.60 / 23.39 |
| 256K | 10709 (72.1%) | 2.50 | 0.19 / 0.341 | 20.86 / 24.57 / 24.01 / 25.80 |
| 512K | 9433 (63.5%) | 5.00 | 0.203 / 0.204 | 18.37 / 24.33 / 20.21 / 25.37 |
| 1M | 6901 (46.5%) | 10.00 | 0.176 / 0.211 | 13.87 / 19.28 / 24.44 / 6.60 |

Tuning at 1M (`--cuda-graph 1 --elastic 1 --kv q4_0`) brings decode back to 25.95 / 30.12 / 33.72 / 25.53 and vram_experts to 11829/14848 (79.7%) — see [`bench/README.md`](bench/README.md) and `bench/raw/tuning/`.

---

## Machine (same box as the companion cookbooks)

| Item | Value |
|---|---|
| Laptop | MECHREVO yaoshi16 Super (`GM6IX8B`) |
| CPU | Intel Core i9-14900HX |
| GPU 0 | RTX 4080 Laptop 12 GB (`12282 MiB`), sm_89 |
| GPU 1 | RTX 2080 Ti 22 GB (`22528 MiB`), sm_75, external, PCIe 3.0 x4, measured H2D ~2.4–6.5 GB/s depending on the probe |
| RAM | 32 GB (31.7 GiB) — very tight: MemAvail minimums in the logs are 0.065–0.39 GB |
| OS | Windows 11 (22H2, build 10.0.22621) |
| Build | CMake + Ninja, Release, MSVC 19.44, CUDA 13.0.48, `-DCMAKE_CUDA_ARCHITECTURES=75;89`, `ptxas` verbose shows 0 spill (see unit-test logs) |
| Model | `NemoChonk-Nano-95B-A7B-Heretic-IQ3_XXS.gguf`, 38,759,071,200 B, sha256 `d452d03562f624aa9f477f79e9b08a0da898cb0d9795b37921bed31c471c207c` (from `synthetic0x/NemoChonk-Nano-95B-A7B-Heretic-GGUF`) |
| MTP | GGUF built-in head (`blk.40`; `--info`: `mtp: present (depth=3, layers=1, is_moe=1, shortcut=1)`), used via `--mtp 1 --mtp-depth 4` |

> Note on the 2080Ti link: all builds here use CUDA 13 with `sm_75;89`. The engine's own probe reports ~3–7 GB/s H2D in the logs copied here; this is a laptop + external-GPU setup without P2P.

---

## Base upstream

- Repo: **Niko1221/Strata** — <https://github.com/Niko1221/Strata>
- PR: **#10138** — <https://github.com/Niko1221/Strata/pull/10138>
- Base head: `5f988b222a662c79b8342b7a526244ac63762211` (`5f988b2`, self-reports engine 0.1.84)
- IQ3_XXS dequant fix branch: PR #10138 head + our iqfix (the patches here are against `5f988b2`).
- Our comments on PR #10138 (chronological):
  - initial garbled-output report: <https://github.com/Niko1221/Strata/pull/10138#issuecomment-7880742281>
  - iqfix diff: <https://github.com/Niko1221/Strata/pull/10138#issuecomment-7880834356>
  - C1 SWAR diff: <https://github.com/Niko1221/Strata/pull/10138#issuecomment-7883825510>
  - C2 shared-LUT diff: <https://github.com/Niko1221/Strata/pull/10138#issuecomment-7884022958>
  - C4 grouped-prefill shared-LUT diff: <https://github.com/Niko1221/Strata/pull/10138#issuecomment-7884570110>
  - replies to SvenMeyer and satwareAG-ironMike: <https://github.com/Niko1221/Strata/pull/10138#issuecomment-7884559041>, <https://github.com/Niko1221/Strata/pull/10138#issuecomment-7884559500>

---

## Repo layout

```
README.md                       this file
REPRO.md                        short reproduction checklist
patches/
  README.md                     apply order, state hashes, what each patch does
  00-iqfix-dequant.patch
  01-c1-swar.patch
  02-c2-iq3xxs-grid-shared.patch
  04-c4-grouped-prefill-grid-shared.patch
  abandoned/
    03-c3-iq3xxs-2sb-abandoned.patch   kept for the record; not part of the chain
0.2.36/
  README.md                     rebase onto 0.2.36/0.1.88 + A/B + 716K results
  0.2.36-B-c1c2c4-rebase.diff   C1/C2/C4 rebased on 616f12d + merged main
bench/
  README.md                     summary tables + raw log index
  raw/                          redacted raw logs (local paths replaced by placeholders)
docs/
  root-cause.md                 why IQ3_XXS was garbled and slow (root-cause chain)
  patches.md                    each patch: what it does, gain, risk
  not-taken.md                  options tried or considered and not used
  reproduce.md                  build + apply + run + measure
  acknowledgements.md           upstream, community contributors, references
LICENSE / LICENSE-MIT           docs+data CC BY 4.0 / patches MIT (same split as the other cookbooks)
```

## 0.2.36 update (2026-12-21)

Added [`0.2.36/`](0.2.36/README.md): C1/C2/C4 rebased onto PR #10138 head `616f12d4` with `main` merged in (`69332f62`, includes the 0.1.88 pp-pool hotfix `5e99cab0`); our iqfix is already upstream as #129. Clean apply, 331-line single-file diff (`0.2.36/0.2.36-B-c1c2c4-rebase.diff`); A/B both `nc_unit_test` ALL PASS; C1 bit-exact re-check 69,632 combinations 0 mismatch.

- 32K `--bench` (mtp0, temp0, KV bf16 default), B vs A: pp 2532 633.21→**853.20** (+34.8%), tg 2532 17.21→**21.85** (+26.9%), pp 24037 648.05→**860.10** (+32.7%), tg 24037 16.85→**22.91** (+36.0%).
- 716K multi-needle (B, `--ctx 716800`, MTP d4 + cuda-graph + elastic + kv q4_0): prompt 676,830 tok, **3/3** exact keys with `max_tokens=1024`, finish=stop, pp 282.9, tg 26.91, VRAM hit 92.3%, MTP accept 53.6%.
- 32K 4-shot server A/B and further notes are in `0.2.36/README.md`.

## What is NOT claimed

- One machine, one model file, two GPUs of different generations (`sm_75` + `sm_89`); no multi-GPU/Multi-node generality is claimed.
- Quality gate was 4 short probes (correct answer on all): `2`, `Hello…`, `42`, `7319`, plus later 1M `--kv q4_0` multi-needle / multi-turn probes (§1 of `bench/README.md`: T1 3/3, T3 old values 3/3, T2 old+position missing due to output budget) and a 716K multi-needle 3/3 (`0.2.36/README.md`). No broad long-form quality battery was run.
- `C2`/`C4` only touch `IQ3_XXS`. `IQ3_S` is deliberately untouched (PR #1424 reports −3–13% on sm_86 for IQ3_S with shared-LUT changes; that was the reason to stay with IQ3_XXS only).
- We did **not** use `DMTP5.strata`, `STRATA_BF16_TC`, or `--vram-reserve-gb 0.25` (see `docs/not-taken.md`).
- Local absolute paths in the raw logs are redacted (`<MODELS>`, `<AUDIT>`, `<BUILD-…>`, …); the numbers are unchanged.

## License

- Patches: MIT (see `LICENSE-MIT`; same license as upstream Strata).
- Docs and measurement data: CC BY 4.0 (see `LICENSE`), the same split as the companion cookbooks.

## Acknowledgements

See [`docs/acknowledgements.md`](docs/acknowledgements.md). In short: Niko1221/Strata and PR #10138; SvenMeyer (GGUF + DMTP5.strata bug reports, PRs #10436/#10438); satwareAG-ironMike (windows 1–7 community benchmarks, including `--vram-reserve-gb 0.25`); @Haoduo9 (IQ dequant no-op lead and #7873838818/#7874242578); @RubenTorney PR #125; and the upstream `engine/src/kernels/cuda/iq_kernels.cu` shared-LUT / XOR-sign techniques.
