# Reproduce (checklist)

Full details: [`docs/reproduce.md`](docs/reproduce.md).

1. `git clone https://github.com/Niko1221/Strata.git && git checkout 5f988b222a662c79b8342b7a526244ac63762211`; `git config core.autocrlf false`.
2. Windows only: make sure `engine/src/nemochonk/nc_image_ids.hpp` has the `_WIN32` `process.h`/`_getpid` guard (see `docs/reproduce.md` §1).
3. Ensure `engine/src/nemochonk/nc_kquant_kernels.cu` is **LF**-terminated, then apply in order:
   `patches/00-iqfix-dequant.patch`, `01-c1-swar.patch`, `02-c2-iq3xxs-grid-shared.patch`, `04-c4-grouped-prefill-grid-shared.patch`
   with `git -c core.autocrlf=false apply`. Do **not** apply `patches/abandoned/03-…`.
4. Verify `sha256sum engine/src/nemochonk/nc_kquant_kernels.cu` → `0f96b17c70b97e46ced620236d36dd6fe38a47aa7e536db8c715187a1c2b30dd`.
5. Build (MSVC 19.44 + CUDA 13.0, Ninja, `-DCMAKE_CUDA_ARCHITECTURES="75;89"`):
   `cmake -S engine/src/nemochonk -B build-c4 -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES="75;89"`, then `cmake --build build-c4 --target strata-nemochonk nc_unit_test -j 8`.
6. `nc_unit_test.exe`: expect IQ3_XXS `min_cos=0.9999906`, IQ3_S `min_cos=0.9999902`; only `[FAIL] Image disk cache` fails.
7. Run the benches:
   - 32K: `strata-nemochonk --model <MODEL> --gpus 2 --ctx 32768 --mtp 0 --lookup 0 --temp 0 --expert-profile off --bench --pp 2532,24037 --tg 128 --repeats 3`
   - 32K + d4: same with `--mtp 1 --mtp-depth 4` instead of `--mtp 0`
   - 1M + d4 + final flags: `--ctx 1048576 --mtp 1 --mtp-depth 4 --cuda-graph 1 --elastic 1 --kv q4_0` (same bench args)
   - Final acceptance: server mode `--port 8080` + 4 requests (see `docs/reproduce.md` §5)
8. Compare with `bench/README.md`; raw logs are in `bench/raw/`.
