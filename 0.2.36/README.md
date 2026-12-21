# 0.2.36 update — rebased C1+C2+C4 on the hotfixed PR head (2026-12-21)

This folder is the 0.2.36/0.1.88 follow-up to the `5f988b2` patches in `../patches/`.

## Base

- Fork branch: `RubenTorney/Strata:feat/nemochonk-nano-95b` at `616f12d4` (PR #10138 head, 245 commits on top of `5f988b2`; OPEN).
- Merged `upstream/main` (`69332f62`, which contains the 0.1.88 pp-pool hotfix `5e99cab0` and `04fead52`) into it: clean merge, no conflicts; local merge commit `72c55146`.
- Our iqfix is already upstream as #129 (`3a59b11` "add native IQ2_XS/IQ2_S/IQ3_XXS/IQ3_S dequant + GEMV safety net"), so it is **not** re-applied here. Only C1/C2/C4 are rebased.
- Diff: [`0.2.36-B-c1c2c4-rebase.diff`](0.2.36-B-c1c2c4-rebase.diff) — 331 lines, single file `engine/src/nemochonk/nc_kquant_kernels.cu` (sha256 of the diff `DD116783765413DD3B038A3C4F81A7D0D9A7D539E10AE85A9F5D744BCE4DCEB3`).

## Builds

| | source state | exe sha256 | size | `nc_unit_test` |
|---|---|---|---|---|
| **A** = merged head (stock 0.2.36/0.1.88) | `nc_kquant_kernels.cu` sha `AA19FC39…27249B52` | `1793AAB86A81A240B1FB8A453C815EE6A4586031796E2C80A6CA1FCEFCD7490C` | 17,357,824 B | **ALL PASS** |
| **B** = A + C1/C2/C4 rebase | `nc_kquant_kernels.cu` sha `B3A616DA…6AF1961E` | `7C72642515D454C83A007F338FD95C0ACD843C8850E0CB79754EE3E7A4D3EA8C` | 17,422,336 B | **ALL PASS** |

- Built with MSVC 19.44 + CUDA 13.0.48, CMake/Ninja Release, `-DCMAKE_CUDA_ARCHITECTURES=75;89`; exes self-report `strata-nemochonk 0.1.88`.
- `nc_unit_test` values (same for A and B): IQ3_XXS `min_cos=0.9999906`, IQ3_S `0.9999902`, MoE batched 1.0000000; MXFP4_BLK/IQ3_XXS 0.9999908, IQ3_XXS/MXFP4_BLK 0.9999905, TC grouped IQ3_XXS/IQ2_XXS and IQ4_NL/IQ3_XXS PASS. (0.2.36 also fixed the old `Image disk cache` failure — the suite now exits 0 / ALL PASS.)
- C1 bit-exact re-check on the 0.2.36 tables: 5 IQ grids × 16 sign nibbles = **69,632 combinations, 0 mismatch**; sign table 128/128 = popcount parity.

## 32K `--bench` A vs B (mtp0, lookup0, temp0; pp 2532/24037, tg 128, 3 repeats; `--expert-profile off`; **KV bf16 default, no `--cuda-graph`/`--elastic`**)

| metric (median of 3) | A | B | B/A |
|---|---:|---:|---:|
| pp 2532 (tok/s) | 633.21 | **853.20** | +34.8% |
| tg 2532 (tok/s) | 17.21 | **21.85** | +26.9% |
| pp 24037 (tok/s) | 648.05 | **860.10** | +32.7% |
| tg 24037 (tok/s) | 16.85 | **22.91** | +36.0% |

- Same VRAM experts on both: 12095/14336 (84.4%); ready A 100.9 s / B 98.3 s.
- Exactly the same 32K bench as in `../bench/README.md` §1, only the engine base changed.

## 32K server 4 requests, A vs B (MTP d4; `--ctx 32768 --mtp 1 --mtp-depth 4 --cuda-graph 1 --elastic 1 --kv q4_0 --gpus 2`)

All 4 answers correct on both (**2 / greeting / 42 / 7319**), finish=stop (A #2 hit `length` at max_tokens=128 with content `Hello`), request-period read +0, vram_experts 11917/14848 (80.3%).

| # | A pp / tg / MTP acc | B pp / tg / MTP acc |
|---|---|---|
| 1+1? | 17.2 / 31.33 / 61.5% | 15.8 / **34.64** / 60.7% |
| Hello (T=1) | 86.3 / 30.62 / 54.3% | 94.5 / 27.12 / 41.5% |
| 2532 tok | 494.8 / 25.19 / 47.6% | 548.8 / **41.54** / 59.4% |
| 24,037 tok | 614.2 / 25.92 / 47.5% | 795.7 / **29.62** / 47.5% |

Single shots at T=1 for #2; treat these as "same order of magnitude", not a conclusion (see the clean bench above).

## 716K multi-needle quality (B, `--ctx 716800 --mtp 1 --mtp-depth 4 --cuda-graph 1 --elastic 1 --kv q4_0 --gpus 2`)

Prompt: 676,830 tok (1,207,051-char material with the same three old→final needles and rewritten 3 questions as `../bench/README.md` §1, trimmed from the 1M base).

- First attempt with `max_tokens=512`: `finish=length`, content empty (1309-char reasoning consumed the budget — budget/shape failure, same family as the 1M T2 note).
- Second attempt with `max_tokens=1024`: **content exactly 3/3** (`三号柜：K7M2-XQ4P` / `七号柜：R9T5-WN2K` / `十一号柜：B4C8-YH6V`), `finish=stop`, 488 output tokens (586-char reasoning).
- Engine: **pp 676,830 (282.9 tok/s, 2392.2 s) / tg 488 (26.91 tok/s) / VRAM hit 92.3% / MTP accept 53.6%**; request-period read +0; MemAvail after requests 0.243 GB; ready 106.9 s; vram_experts 11839/14848 (79.7%).

## `--help` / log notes

- The GGUF engine's `--help` has only `--mtp`, `--mtp-depth`, `--mtp-adaptive`, `--mtp-sample`, `--mtp-dir`, `--mtp-gguf`, `--lookup*`; there is **no fast/partial switch** (Fast Partial-MTP is ncx/`.strata`-only).
- The GGUF engine log has **no `tier` field**: it prints `vram_experts N/14848`, `Host RAM experts`, `promote=3` (dynamic LRU goes through `--promote`). The "4-layer dynamic expert" mention in the 0.2.36 control/docs does not show up as a separate switch in this engine.

## Raw logs / audit (local, not committed here)

- `_audit\0.2.36-A-build-20261221.log`, `0.2.36-B-build-20261221.log`, `0.2.36-A-unit-test-20261221.log`, `0.2.36-B-unit-test-20261221.log`
- `0.2.36-A-bench-32k-20261221.log`, `0.2.36-B-bench-32k-20261221.log`
- `0.2.36-A-final-32k-run-20261221.log` (+ `0.2.36-A-final-32768-*`), `0.2.36-B-final-32k-run-20261221.log` (+ `0.2.36-B-final-32768-*`)
- `0.2.36-B-716k-run-20261221.log` (run 1, max512) / `0.2.36-B-716k-run2-20261221.log` (run 2, max1024) / `0.2.36-B-716k-*-result.json`
- Summary: `_audit\0.2.36-A-B与716K-20261221.md`
