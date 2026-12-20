# Reproduce

Target configuration: Windows 11, RTX 4080 Laptop 12 GB (sm_89) + RTX 2080Ti 22 GB (sm_75), 32 GB RAM, `NemoChonk-Nano-95B-A7B-Heretic-IQ3_XXS.gguf` (38.76 GB).

## 1. Get the engine source at the base

```bash
git clone https://github.com/Niko1221/Strata.git strata
cd strata
git checkout 5f988b222a662c79b8342b7a526244ac63762211
git config core.autocrlf false
```

(PR #10138 is the source of this commit; the base file hash is in `patches/README.md`.)

### Windows portability prerequisite (not one of our patches)

The `5f988b2` source we built from had one Windows fix in `engine/src/nemochonk/nc_image_ids.hpp` (without it the build fails on MSVC):

```cpp
#pragma once

#ifdef _WIN32
#include <process.h>
#define getpid _getpid
#else
#include <unistd.h>
#endif
```

Apply that if your checkout still has a bare `#include <unistd.h>`.

## 2. Apply the patches

Make sure `engine/src/nemochonk/nc_kquant_kernels.cu` is LF-terminated (the upstream Git checkout on Windows may be CRLF). Then:

```bash
git -c core.autocrlf=false apply patches/00-iqfix-dequant.patch
git -c core.autocrlf=false apply patches/01-c1-swar.patch
git -c core.autocrlf=false apply patches/02-c2-iq3xxs-grid-shared.patch
git -c core.autocrlf=false apply patches/04-c4-grouped-prefill-grid-shared.patch
sha256sum engine/src/nemochonk/nc_kquant_kernels.cu
# expected (LF): 0f96b17c70b97e46ced620236d36dd6fe38a47aa7e536db8c715187a1c2b30dd
```

Expected intermediate hashes: iqfix `6c3845fe…`, C1 `1e202cd0…`, C2 `be093219…` (full values in `patches/README.md`). The C3 patch in `patches/abandoned/` is **not** applied.

## 3. Build

Tools used: Visual Studio Build Tools 2022 (MSVC 19.44), CUDA Toolkit 13.0 (`13.0.48`), CMake, Ninja.

```bat
call "C:\BuildTools\VC\Auxiliary\Build\vcvars64.bat"
set "PATH=C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.0\bin;%PATH%"
set "CUDACXX=C:/Program Files/NVIDIA GPU Computing Toolkit/CUDA/v13.0/bin/nvcc.exe"
cmake -S engine\src\nemochonk -B build-c4 -G Ninja -DCMAKE_BUILD_TYPE=Release ^
  -DCMAKE_CUDA_ARCHITECTURES="75;89" -DCMAKE_CUDA_COMPILER="%CUDACXX%"
cmake --build build-c4 --target strata-nemochonk nc_unit_test -j 8
```

The resulting `build-c4\strata-nemochonk.exe` (our build, 16,470,016 B) has sha256 `14769df516b940b69f77dab7ec79811cb2c70b4937a8eb7671bc9fed404ff42e`. Exact binary hashes depend on the toolchain.

### Unit test

```powershell
$env:PATH="C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.0\bin;$env:PATH"
.\build-c4\nc_unit_test.exe
```

Expected: `K-Quant IQ3_XXS CUDA(M=1/4/6/16) min_cos=0.9999906`, `K-Quant IQ3_S … min_cos=0.9999902`, TC grouped IQ3_XXS parity PASS. The suite exits 1 because of the unrelated `[FAIL] Image disk cache` item (see `bench/raw/unit-tests/`).

## 4. Model

Put `NemoChonk-Nano-95B-A7B-Heretic-IQ3_XXS.gguf` (sha256 `d452d03562f624aa9f477f79e9b08a0da898cb0d9795b37921bed31c471c207c`, 38,759,071,200 B) somewhere and use its path as `<MODEL>`. It is **not** included in this repo.

## 5. Bench commands

### 32K `--bench` (no MTP)

```powershell
.\build-c4\strata-nemochonk.exe --model <MODEL> --gpus 2 --ctx 32768 --mtp 0 --lookup 0 --temp 0 `
  --expert-profile off --bench --pp 2532,24037 --tg 128 --repeats 3
```

### 32K `--bench` with MTP depth 4

Same command with `--mtp 1 --mtp-depth 4` instead of `--mtp 0`.

### 1M `--bench` with MTP depth 4 + final flags

```powershell
.\build-c4\strata-nemochonk.exe --model <MODEL> --gpus 2 --ctx 1048576 --mtp 1 --mtp-depth 4 `
  --cuda-graph 1 --elastic 1 --kv q4_0 --lookup 0 --temp 0 --expert-profile off `
  --bench --pp 2532,24037 --tg 128 --repeats 3
```

### Final acceptance (server, 4 requests, 32K and 1M)

Start the server (voice services if any were stopped first):

```powershell
.\build-c4\strata-nemochonk.exe --model <MODEL> --port 8080 --gpus 2 --ctx 32768 `
  --mtp 1 --mtp-depth 4 --cuda-graph 1 --elastic 1 --kv q4_0
```

Poll `http://127.0.0.1:8080/health` until `status=ok`, then POST four `/v1/chat/completions` requests (temperature 0/1/0/0, max_tokens 64/128/32/256):
1. `1+1=?` → expect `2`
2. `Say hello in one sentence.` → natural greeting
3. 250×`The quick brown fox jumps over the lazy dog. ` + `Now: what is 17 + 25? Reply with just the number.` → expect `42`
4. 1200× the same line + `The secret code is 7319.` + 1200× the line + `What is the secret code? Reply with just the number.` → expect `7319`

Repeat with `--ctx 1048576`. The request JSON `timings` gives `predicted_per_second`, `prompt_per_second`, `mtp_accept_pct`, `vram_hit_pct`; `ReadTransferCount` of the engine process before/after each request gives the request-period disk read (expected +0). For MemAvail sampling use the CSV logs in `bench/raw/final-accept/` as a shape.

## 6. What to compare against

Use `bench/README.md` §1–§4 and the raw logs in `bench/raw/`. Keep in mind:
- the same-day reruns are in `bench/raw/bench-32k/*-rerun.log`;
- bench tg has ±5% run-to-run noise; the first repeat is cold;
- `--expert-profile off` must be used for bench comparability (auto writes a `.eprof` file on exit, which would then be loaded by the next run).
