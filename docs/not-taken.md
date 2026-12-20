# Tried or considered, not taken

Everything here was either measured on this box and did not help, or deliberately left out. Numbers are from the same machine unless noted.

## Not used in the chain

### `--vram-reserve-gb 0.25` — no measurable speed gain here
- On our shared-LUT build (C2, 32K bench), lowering the reserve from the default 0.375 to 0.25 freed 111 expert slots: `vram_experts` 12132 → **12243/14336 (85.4%)**, but median tg was flat within noise: 2532 **24.25** vs 24.40, 24037 **23.63** vs 23.53 (pp ~same). Log: `bench/raw/bench-32k/c2-vram-reserve-0.25-32k.log`.
- satwareAG-ironMike's window-7 report on a 12 GB RTX 3060 (native MXFP4 safetensors, sm_86) saw +1–4% pp with +2 slots from the same flag. So the effect is box/VRAM-budget specific; we did not adopt it.
- Note: `--expert-profile auto` wrote a `.gguf.eprof` at exit during this arm; we deleted it afterwards so later runs did not preload it. The final acceptance runs used `--expert-profile off` (eprof=0) for comparability.

### `DMTP5.strata` + `--mtp-gguf` — not used; built-in GGUF MTP is used instead
- The GGUF has an MTP head built in: `--info` says `mtp: present (depth=3, layers=1, is_moe=1, shortcut=1)`; `blk.40` is the MTP block. `--mtp 1 --mtp-depth 2/3/4` uses it directly; no `--mtp-gguf` needed.
- `NemoChonk-Nano-95B-A7B-DMTP5.strata` starts with magic `STRATA` (Native `.strata`, `strata_v3.1_c1.2`); `--info` reports `mtp: none`, and the GGUF engine's `--mtp-gguf` expects a GGUF file — so the `.strata` DMTP5 is not usable on this path. Logs: `bench/raw/mtp/`.
- SvenMeyer's GGUF trunk + `DMTP5.strata` bug reports (stale `gpu_buckets`/`cpu_buckets`, `avail_b` double-spend OOM, DFlash2 HTTP dispatch) were not hit here precisely because we did not mix `.strata` MTP; we thanked them and noted this on PR #10138.

### `STRATA_BF16_TC` — not used
- No arm of the chain sets `STRATA_BF16_TC`. The TC grouped prefill path (`kq_tc_type` includes IQ3_XXS) is used by the engine on sm_80+ (the 4080) for `M > 6`; the 2080Ti (sm_75) uses the dp4a grouped path. C4 stages the grid in both.
- We also did not try `--cuda-graph`, `--elastic`, `--kv q4_0` as patch changes — those are runtime flags (see below).

### `--lookup 3` — no gain (slower in clean sessions)
- On the iqfix build, 1M: `--cuda-graph 1 --lookup 3` vs `--cuda-graph 1`: decode 14.81/21.87/20.87/15.92 vs 15.75/23.24/19.99/16.49 (no gain). 32K bench: `--lookup 3` appeared to give 62–67 tok/s, but the 14 repeated prompts produced byte-identical reasoning ("17+25=42" even for Paris/Tokyo/Berlin), i.e. suffix lookup was copying earlier context.
- A clean test (6 new sessions, 3 new questions per arm, one question per fresh session) showed `--lookup 0` median UI 31.04 / engine tg 30.46 / mtp 64.0%, vs `--lookup 3` 27.83 / 26.66 / 56.7% — **lookup3 slower on all 3 questions** (−10.3% / −12.5%). PR #10407's sampling fix was therefore not ported.

### `--promote 0` — worse
- 1M arm: `--cuda-graph 1 --promote 0` gave decode 18.64/14.22/13.00/14.39, `vram_hit` falling to ~46%, prefill ~118 tok/s. Keep promotion on (default 3).

### Shared-LUT changes for `IQ3_S` — not done
- C2/C4 stage the grid only for `IQ3_XXS` (`kq_stage_iq3xxs_grid<QT>` compiles to a no-op for other types) and `warp_dot_iq3s` is untouched.
- Reason: PR #1424's sm_86 report shows the same class of LUT-to-shared change leaves IQ3_XXS unchanged but costs IQ3_S −3–13%. Our IQ3_XXS-only result (+24–31% decode) is on a different type; we did not want to risk IQ3_S on this box without a separate test.

### C3 — 2 superblocks per iteration (abandoned)
- Details in `docs/patches.md` and `patches/abandoned/03-c3-iq3xxs-2sb-abandoned.patch`: unit test passes, 32K bench flat-to-slightly-slower vs C2. Rejected; kept for the record.

## Runtime flags that ARE part of the recommended configuration (not patches)

These were tuned on the iqfix build (MTP depth 2) at 1M/512K (`bench/raw/tuning/`):

| 1M config | vram_experts | kv_est | decode q1/q2/q3/q4 | verdict |
|---|---:|---:|---|---|
| bf16 baseline | 6901 (46.5%) | 10.00 GiB | 13.87/19.28/24.44/6.60 | reference |
| `--cuda-graph 1` | 6901 | 10.00 | 15.75/23.24/19.99/16.49 | helps the long prompt (6.60→16.49) |
| `--elastic 1` (with cg1) | **11829 (79.7%)** | 10.00 | 25.39/30.85/23.36/22.00 | **key win**: KV↔expert VRAM borrowing |
| `--kv q4_0` (with cg1+elastic1) | 11829 | **4.25** | **25.95/30.12/33.72/25.53** | adds a bit; **final 1M config** |

Final flag sets used in the acceptance: `--gpus 2 --ctx 32768|1048576 --mtp 1 --mtp-depth 4 --cuda-graph 1 --elastic 1 --kv q4_0`.

## Quality / coverage gaps (not hidden)

- Quality gate = 4 short probes (`2`, `Hello…`, `42`, `7319`). **No long-form / multi-turn / needle quality test of `--kv q4_0`** was run; that remains an open item. The `--kv q4_0` choice is justified by speed/memory and the 4-shot gate only.
- The 32K→1M ladder (KV bf16, no cuda-graph/elastic) used MTP depth 2; the later C1/C2/C4 + MTP depth 4 + cuda-graph/elastic/q4_0 runs were done at 32K and 1M only (not at 64K–512K).
- One machine / one model / one driver state; the two GPUs are different architectures with no P2P. USB-attached 2080Ti I/O can vary (engine probe reported 3.2–6.5 GB/s H2D across runs in the logs).
- C2/C4 gains were measured with `--expert-profile off` in `--bench`; in server mode the default `auto` hot-expert profile is active and was used in the ladder/tuning/final acceptance (eprof=0 shown in logs; no `.eprof` file left behind).
- Unit test `[FAIL] Image disk cache` is unrelated to quantization and fails on every build here (including C1 baseline).
- Local absolute paths in raw logs are redacted; original logs remain in the local audit folder only.
