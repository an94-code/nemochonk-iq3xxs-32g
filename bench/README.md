# bench/ — measurements and raw logs

All numbers below were produced on 2026-12-20 on the machine described in the top-level README:
Windows 11, MSVC 19.44, CUDA 13.0.48, `-DCMAKE_CUDA_ARCHITECTURES=75;89`, RTX 4080 Laptop 12 GB + RTX 2080Ti 22 GB (32 GB RAM), Heretic IQ3_XXS GGUF (38.76 GB, sha256 `d45203…`), built-in MTP head (`blk.40`).

**Three kinds of runs are mixed in this folder — don't compare across kinds without checking the flags:**

1. **`--bench` runs** (headless): `--bench --pp '2532,24037' --tg 128 --repeats 3`, `--temp 0 --lookup 0`, `--expert-profile off`, fresh process per arm. Values are the medians of 3.
2. **Server runs, 4 requests**: `strata-nemochonk --port 8080 …`, requests `1+1=?` (T=0), `Say hello in one sentence.` (T=1.0), 2532-token prompt → `17+25?` (T=0), 24,037-token prompt → secret code `7319` (T=0, max_tokens 256). Decode/acceptance are per request from the engine's `[nc-http]`/JSON `timings` (`predicted_per_second`, `mtp_accept_pct`).
3. **Context-ladder runs**: server runs at ctx 65536…1048576 with iqfix build + `--mtp 1 --mtp-depth 2`, KV bf16, no cuda-graph/elastic (the earlier build of the line).

Local absolute paths inside the raw logs were replaced with placeholders (`<MODELS>`, `<AUDIT>`, `<BUILD-…>`, `<DSH>`, `<WORKSPACE>`, `<USER>`); numbers and messages are unchanged.

---

## 1. 32K `--bench`, no MTP (`--mtp 0`)

Command: `strata-nemochonk.exe --model <MODELS>\NemoChonk-Nano-95B-A7B-Heretic-IQ3_XXS.gguf --gpus 2 --ctx 32768 --mtp 0 --lookup 0 --temp 0 --expert-profile off --bench --pp 2532,24037 --tg 128 --repeats 3`

| build | pp 2532 | tg 2532 | pp 24037 | tg 24037 | vram_experts | log |
|---|---:|---:|---:|---:|---:|---|
| iqfix baseline | 627.66 | 17.03 | 644.92 | 16.88 | 12132/14336 (84.6%) | `raw/bench-32k/baseline-32k.log` |
| C1 | 743.91 | 18.64 | 758.57 | 18.96 | 12132/14336 (84.6%) | `raw/bench-32k/c1-32k.log` |
| C2 | 734.63 | 24.40 | 764.02 | 23.53 | 12132/14336 (84.6%) | `raw/bench-32k/c2-32k.log` |
| C2 rerun (same day) | 741.88 | 23.38 | 759.66 | 23.60 | 12132/14336 | `raw/bench-32k/c2-32k-rerun.log` |
| C4 | 841.87 | 23.36 | 869.33 | 23.78 | 12132/14336 (84.6%) | `raw/bench-32k/c4-32k.log` |
| C4 rerun | 844.32 | 23.01 | 867.30 | 22.96 | 12132/14336 | `raw/bench-32k/c4-32k-rerun.log` |
| C3 (abandoned) | 724.07 | 22.87 | 738.54 | 22.93 | 12132/14336 | `raw/bench-32k/c3-abandoned-32k.log` |
| C3 rerun | 720.49 | 23.90 | 739.26 | 23.25 | 12132/14336 | `raw/bench-32k/c3-abandoned-32k-rerun.log` |
| C2 + `--vram-reserve-gb 0.25` (eprof auto) | 735.31 | 24.25 | 758.66 | 23.63 | **12243/14848 (85.4%)** | `raw/bench-32k/c2-vram-reserve-0.25-32k.log` |

Per-shot tg (three repeats):
- baseline: 2532 `16.57 / 17.03 / 17.65`; 24037 `15.98 / 16.88 / 16.88`
- C1: 2532 `18.64 / 18.39 / 18.89`; 24037 `18.96 / 19.17 / 18.63`
- C2: 2532 `21.78 / 24.40 / 24.61`; 24037 `22.92 / 23.53 / 23.76`
- C2 rerun: 2532 `21.58 / 23.38 / 24.53`; 24037 `23.50 / 23.66 / 23.60`
- C4: 2532 `22.21 / 23.36 / 23.69`; 24037 `21.79 / 23.78 / 23.89`
- C4 rerun: 2532 `21.83 / 23.01 / 24.32`; 24037 `22.17 / 23.52 / 22.96`
- C3: 2532 `22.20 / 22.87 / 24.62`; 24037 `22.91 / 23.58 / 22.93`
- C3 rerun: 2532 `21.81 / 23.90 / 24.22`; 24037 `22.99 / 23.25 / 23.37`

Noise note: the first repeat of each `--bench` run is the cold one (lower pp/tg). tg varies ≈ ±5% between same-day runs; the decode kernels of C2 and C4 are byte-identical, so C2 vs C4 tg differences are measurement noise. Reruns were added for this reason.

## 2. 32K `--bench` with MTP depth 4 (`--mtp 1 --mtp-depth 4`)

Command: as above with `--mtp 1 --mtp-depth 4` instead of `--mtp 0`. Logs: `raw/bench-32k/*-mtpd4-32k.log`.

| build | pp 2532 | tg 2532 | acc 2532 | pp 24037 | tg 24037 | acc 24037 |
|---|---:|---:|---:|---:|---:|---:|
| iqfix baseline + d4 | 602.77 | 33.42 | 62.9% | 619.86 | 30.47 | 57.9% |
| C1 + d4 | 684.62 | 37.69 | 61.4% | 726.21 | 34.33 | 56.5% |
| C2 + d4 | 704.78 | 39.39 | 65.2% | 729.60 | 34.32 | 59.2% |

(vram_experts 11811/14848 (79.5%), Host RAM experts 33.75 GiB, ready ~103 s.)

## 3. 1M `--bench` with MTP depth 4 + `--cuda-graph 1 --elastic 1 --kv q4_0`

Command: `--gpus 2 --ctx 1048576 --mtp 1 --mtp-depth 4 --cuda-graph 1 --elastic 1 --kv q4_0 --lookup 0 --temp 0 --expert-profile off --bench --pp 2532,24037 --tg 128 --repeats 3`. Logs: `raw/bench-1m/`.

| build | pp 2532 | tg 2532 | acc 2532 | pp 24037 | tg 24037 | acc 24037 | vram_experts |
|---|---:|---:|---:|---:|---:|---:|---:|
| C1 + d4 | 660.90 | 36.38 | 58.8% | 679.06 | 34.17 | 55.1% | 11829/14848 (79.7%) |
| C2 + d4 | 673.08 | 36.52 | 56.8% | 679.23 | **38.51** | 59.9% | 11829/14848 (79.7%) |

Per-shot tg: C1 2532 `36.94 / 36.38 / 35.79`, 24037 `33.21 / 38.67 / 34.17`; C2 2532 `34.49 / 36.52 / 38.50`, 24037 `38.51 / 37.71 / 40.79` (wide spread; +12.7% median at 24K, flat at 2.5K).

## 4. Final acceptance — C4 server, 4 requests, 32K and 1M

Build: C4 (`iqfix + C1 + C2 + C4`), exe sha256 `14769DF516B940B69F77DAB7EC79811CB2C70B4937A8EB7671BC9FED404FF42E`.
Command: `strata-nemochonk.exe --model <MODELS>\NemoChonk-Nano-95B-A7B-Heretic-IQ3_XXS.gguf --port 8080 --gpus 2 --ctx <32768|1048576> --mtp 1 --mtp-depth 4 --cuda-graph 1 --elastic 1 --kv q4_0`.

### 32K

- ready 104.5 s; `/health`: `max_ctx=32768`, `mtp=true`, `mtp_depth=4`, `vram_experts=11946` (`11946/14848 = 80.5%`).
- GPU peaks 4080 10936 / 2080Ti 21086 MiB.
- MemAvail min: load **0.105 GB**, request **0.282 GB** (2.911 after load → 0.388 after requests).
- Disk: 36.128 GiB to ready; request-period **+0 GiB** (each of the 4 requests 0).

| # | prompt | pp tok/s | tg tok/s | hit | MTP acc | finish | answer |
|---|---|---|---:|---:|---:|---:|---|
| 1 | `1+1=?` (T=0) | 18.1 (19 tok) | 33.11 (51 tok) | 92.0% | 55.4% | stop | `2` |
| 2 | `Say hello in one sentence.` (T=1.0) | 96.0 (21) | 31.53 (112) | 96.8% | 51.0% | stop | `Hello! How can I help you today?` |
| 3 | 2532-token prompt → `17+25?` (T=0) | 530.0 (2532) | 44.13 (32) | 97.4% | 58.8% | length (max 32) | `42` |
| 4 | 24,037-token prompt → secret `7319` (T=0) | 784.4 (24037) | 28.77 (18) | 98.5% | 40.0% | stop | `7319` |

(#3 hit `finish=length` because `max_tokens=32` was consumed by reasoning; content was already `42`. Same pattern as earlier rounds.)

### 1M

- ready 104.4 s; `/health`: `max_ctx=1048576`, `mtp=true`, `mtp_depth=4`, `vram_experts=11829` (`11829/14848 = 79.7%`).
- GPU peaks 4080 10932 / 2080Ti 21082 MiB.
- MemAvail min: load **0.065 GB**, request **0.371 GB** (2.780 after load → 0.656 after requests).
- Disk: 36.128 GiB to ready; request-period **+0 GiB**.

| # | prompt | pp tok/s | tg tok/s | hit | MTP acc | finish | answer |
|---|---|---|---:|---:|---:|---:|---|
| 1 | `1+1=?` (T=0) | 20.0 (19 tok) | 35.65 (49 tok) | 90.9% | 66.0% | stop | `2` |
| 2 | `Say hello in one sentence.` (T=1.0) | 91.6 (21) | 29.66 (38) | 95.8% | 45.2% | stop | `Hello!` |
| 3 | 2532-token prompt → `17+25?` (T=0) | 503.9 (2532) | 40.94 (29) | 97.1% | 59.4% | stop | `42` |
| 4 | 24,037-token prompt → secret `7319` (T=0) | 783.6 (24037) | 32.81 (39) | 98.5% | 47.5% | stop | `7319` |

Logs: `raw/final-accept/final-c4-accept-20261220.log`, `strata-final-c4-32768-20261220-175550.err.log` + `.mem.csv`, `strata-final-c4-1048576-20261220-175832.err.log` + `.mem.csv`.

## 5. 32K → 1M ladder (iqfix + MTP depth 2, KV bf16, no cuda-graph/elastic)

Build: iqfix (`5f988b2 + iqfix`). `--ctx` single variable: 65536 → 131072 → 262144 → 524288 → 1048576, 4 requests each. 32K reference is from the earlier IQ3_XXS 32K + MTP d2 server run (`raw/mtp/` and `raw/iqfix-smoke/`).

| ctx | ready | vram_experts | kv_est | GPU peak 4080/2080Ti | read@ready | req read | MemAvail load/req | decode q1/q2/q3/q4 | accept q1/q2/q3/q4 |
|---|---:|---:|---:|---|---:|---:|---|---|---|
| 32K | 103.9 s | 11811 (79.5%) | 0.31 GiB | 10943/21062 | 36.128 GiB | +0 | 0.227/0.373 GB | 26.99/29.63/31.82/25.03–26.65 | 66.7/71.8/70.8/54.1–55.6% |
| 64K | 104.5 s | 11656 (78.5%) | 0.62 | 10947/21074 | 36.128 | +0 | 0.19/0.343 | 26.80/27.17/28.52/26.43 | 66.7/64.8/70.8/54.1% |
| 128K | 103.9 s | 11337 (76.4%) | 1.25 | 10935/21096 | 36.128 | +0 | 0.165/0.555 | 22.54/30.79/32.60/23.39 | 68.2/80.0/73.1/54.1% |
| 256K | 103.4 s | 10709 (72.1%) | 2.50 | 10951/21102 | 36.128 | +0 | 0.19/0.341 | 20.86/24.57/24.01/25.80 | 58.2/55.6/52.9/55.6% |
| 512K | 102.5 s | 9433 (63.5%) | 5.00 | 10927/21082 | 36.128 | +0 | 0.203/0.204 | 18.37/24.33/20.21/25.37 | 60.0/62.7/52.9/54.1% |
| 1M | 99.4 s | 6901 (46.5%) | 10.00 | 10953/21070 | 36.128 | +0 | 0.176/0.211 | 13.87/19.28/24.44/6.60 | 60.0/54.9/70.8/54.1% |

All 4 answers correct at every level (`2`, `Hello…`, `42`, `7319`). Logs: `raw/context-ladder/ladder-<ctx>.err.log` + `.mem.csv`.

## 6. MTP depth 0 / 3 / 2 at 32K (iqfix build, server 4 requests)

| config | ready | vram_experts | read@ready | MemAvail load/req | q1 | q2 | q3 | q4 |
|---|---:|---:|---:|---|---|---|---|---|
| `--mtp 0` | 99.4 s | 12132/14336 (84.6%) | 34.45 GiB | 0.332/0.39 | 16.86 | 15.86 | 15.46 | 17.97 |
| `--mtp 1 --mtp-depth 3` | 103.0 s | 11811/14848 (79.5%) | 36.128 GiB | 0.245/0.166 | 24.68 (62.8%) | 25.86 (59.7%) | 30.61 (62.1%) | 23.91 (42.1%) |
| `--mtp 1 --mtp-depth 2` | 103.9 s | 11811/14848 (79.5%) | 36.128 GiB | 0.227/0.373 | 26.99 (66.7%) | 29.63 (71.8%) | 31.82 (70.8%) | 25.03–26.65 (54.1–55.6%) |

Decode values are tok/s (acceptance in parentheses): d2 ≈ 1.6–2.1× mtp 0; d2 slightly better than d3 on this box (and keeps request-period MemAvail higher). Logs: `raw/mtp/`, `raw/iqfix-smoke/`.

## 7. 1M / 512K engine flags + KV (iqfix build + MTP depth 2, server 4 requests)

| config (ctx 1048576) | ready | vram_experts | kv_est | MemAvail load/req | decode q1/q2/q3/q4 |
|---|---:|---:|---:|---|---|
| bf16 baseline | 99.4 s | 6901 (46.5%) | 10.00 GiB | 0.176/0.211 | 13.87/19.28/24.44/6.60 |
| `--cuda-graph 1` | 100.0 s | 6901 (46.5%) | 10.00 | 0.041/0.137 | 15.75/23.24/19.99/16.49 |
| `--cuda-graph 1 --promote 0` | 111.4 s | 6901 | 10.00 | 5.813/5.10 | 18.64/14.22/13.00/14.39 |
| `--cuda-graph 1 --lookup 3` | 99.8 s | 6901 | 10.00 | 0.029/0.067 | 14.81/21.87/20.87/15.92 |
| `--cuda-graph 1 --elastic 1` | 106.4 s | 11829 (79.7%) | 10.00 | 0.119/0.338 | 25.39/30.85/23.36/22.00 |
| `--kv q8_0` | 99.9 s | 8766 (59.0%) | 6.25 | 0.161/0.239 | 18.40/20.61/26.69/22.52 |
| `--kv q4_0` | 102.3 s | 9742 (65.6%) | 4.25 | 0.169/0.465 | 20.23/25.45/23.22/23.55 |
| `--cuda-graph 1 --elastic 1 --kv q8_0` | 106.3 s | 11829 (79.7%) | 6.25 | 0.263/0.128 | 26.07/28.50/26.41/27.24 |
| **`--cuda-graph 1 --elastic 1 --kv q4_0`** | 106.4 s | **11829 (79.7%)** | 4.25 | 0.134/1.667 | **25.95/30.12/33.72/25.53** |

512K check (`--ctx 524288`):

| config | ready | vram_experts | kv_est | MemAvail load/req | decode q1/q2/q3/q4 |
|---|---:|---:|---:|---|---|
| bf16 baseline | 102.5 s | 9433 (63.5%) | 5.00 | 0.203/0.204 | 18.37/24.33/20.21/25.37 |
| `--cuda-graph 1 --elastic 1` (bf16) | 106.4 s | 11878 (80.0%) | 5.00 | 0.122/1.388 | 29.17/28.37/30.97/23.38 |
| `--cuda-graph 1 --elastic 1 --kv q4_0` | 103.3 s | 11878 (80.0%) | 2.12 | 0.260/0.378 | 27.87/30.39/33.53/23.69 |

All 4 answers correct in every arm; request-period read +0 in every arm. Logs: `raw/tuning/`.

## 8. Host vs GPU profile (`NC_PROF_HOST=1`, C1 build, 32K bench, tg 512, 1 repeat)

Log: `raw/bench-32k/c1-hostprof-32k.log`.

- `wall` 54.2 / 55.7 ms per token
- `router wait` 38.1 / 39.8 ms (**~70%**)
- `dispatch` 1.36 ms
- `cpu experts wait` 3.9 / 4.2 ms (~7%)
- `gpu busy at cpu done` 12% / 11% (i.e. in ~88–89% of layers the CPU experts finished while the GPU was still busy)
- ⇒ **GPU-kernel bound, not host/CPU bound**, which motivated C2/C4 (GPU LUT in shared memory).

## 9. Unit tests (all seeds of the chain)

Files: `raw/unit-tests/c1-unit-test-20261220.log`, `c2-…`, `c3-…`, `c4-…`.

- All builds: `K-Quant IQ3_XXS CUDA(M=1/4/6/16) min_cos=0.9999906 | MoE batched=1.0000000 smem_grp5=1.0000000 tc_grp5=1.0000000`
- `K-Quant IQ3_S CUDA(M=1/4/6/16) min_cos=0.9999902 | MoE batched=1.0000000` (untouched by C1..C4)
- MXFP4_BLK/IQ3_XXS and IQ3_XXS/MXFP4_BLK parity tests pass; TC grouped IQ3_XXS T=100 parity passes.
- The suite still exits 1 on every build because of one unrelated item: `[FAIL] Image disk cache (LRU cap, checksum, age, projector identity)`. That test does not touch quantization/GPU kernels and failed identically on the C1 baseline build.

## 10. Raw log index

```
bench/raw/bench-32k/      baseline, C1, C2, C4, C3(abandoned), reserve0.25, host-prof logs (mtp0 + mtpd4)
bench/raw/bench-1m/       C1/C2 + MTP d4 + cuda-graph1 + elastic1 + kv q4_0
bench/raw/context-ladder/ ladder-65536 .. ladder-1048576 .err.log + .mem.csv (iqfix + MTP d2)
bench/raw/mtp/            MTP d3 / d2 / d2 recheck server logs (iqfix, 32K)
bench/raw/iqfix-smoke/    iqfix 8K 3-shot smoke and 32K mtp0 4-shot (correctness baseline)
bench/raw/tuning/         iqfix 1M/512K flag + KV sweep logs (MTP d2)
bench/raw/final-accept/   C4 + MTP d4 + cuda-graph1 + elastic1 + kv q4_0, 32K and 1M 4-shot logs + MemAvail CSVs + driver log
bench/raw/unit-tests/     nc_unit_test logs for C1, C2, C3, C4
```

## 11. KV q4_0 deep quality at 1M (DSH `_flowtest` session, 2026-12-20)

- Engine: C4 build (sha `14769DF5…`), `--ctx 1048576 --mtp 1 --mtp-depth 4 --cuda-graph 1 --elastic 1 --kv q4_0 --gpus 2`; ready 104.6 s; vram_experts 11829/14848 (79.7%).
- Session: DSH `_flowtest`, `session-ac4e70a6-429c-43fa-8767-93ec91923881`, model `local-nemochonk-1m @ high` (created via API; default model restored).
- Material: 1,686,271 chars → actual prompt **983,020 tok** (DSH system prompt included); same three needles + rewritten questions as §1.
- **T1 (three rewritten questions): 3/3 exact** — `三号柜：K7M2-XQ4P / 七号柜：R9T5-WN2K / 十一号柜：B4C8-YH6V`; **finish=stop**; 670 output tokens (1,748-char reasoning); final request #3 `pp=410,604 (154.4 tok/s) / tg=670 (23.06 tok/s) / hit 87.1% / mtp 53.4%`.
- **T2 (same session, old values + approximate location of the final needles): missing answer** — `finish=length`, content empty, 8,192 tokens all reasoning (40,293 chars; old values `QD7-2M4X / ZK9-5R1P / WV3-8C6T` were found in the reasoning); `pp=213 (89.1) / tg=8192 (30.80) / mtp 73.6%`. Budget/shape failure, not a wrong retrieval.
- **T3 (supplementary: old values only): 3/3 exact** — `三号柜：QD7-2M4X / 七号柜：ZK9-5R1P / 十一号柜：WV3-8C6T`; **finish=stop**; 761 tokens; `pp=286 (94.1) / tg=761 (26.30) / mtp 59.5%`.
- DSH-side finding: `local-llamacpp.streamIdleTimeoutMs` was 900,000 ms; the 983K q4_0 prefill exceeded 15 min with no streamed tokens, so DSH killed attempts #1 and #2 at prompt positions 359,424 and 572,416. It was raised live to 3,600,000 ms via the settings API for the test (then restored); #3 reused the 572,416-token prefix and prefilled the remaining 410,604. Total wall for T1 was 74.9 min. Also `falling-ts-force-compact` autoThreshold (800,000) was bypassed for this session only and restored afterwards.
- 716K multi-needle on 0.2.36-B is in `../0.2.36/README.md`.
