# Acknowledgements

- **Niko1221/Strata** and the PR #10138 author/maintainers — the GGUF NemoChonk engine and the PR branch (`5f988b2`) that everything here builds on.
- **SvenMeyer** — GGUF trunk + `DMTP5.strata`/`DFlash2` bug reports and fixes on PR #10138 (stale `gpu_buckets`/`cpu_buckets`, `avail_b` double-spend OOM, DFlash2 HTTP dispatch) and the standalone PRs #10436/#10438; also 8 GB-laptop benchmarks. We did not hit those bugs because we used the GGUF built-in MTP head and did not use `STRATA_BF16_TC`.
- **satwareAG-ironMike** — community benchmark windows 1–7 on an RTX 3060 12 GB (native MXFP4 path), including the window-7 `--vram-reserve-gb 0.25` (+1–4%) result and the chunk/promote/elastic/cold-path sweeps; the flag-sweep discipline in this repo follows the same "same-window control + repeats + raw logs" style.
- **@Haoduo9** — the IQ dequant no-op lead and the patches referenced in PR #10138 comments #7873838818/#7874242578 (IQ2_XS/IQ2_S/IQ3_S), which pointed to the missing IQ branch in `launch_dequant_t()`.
- **@RubenTorney** — PR #125 (`feat/nemochonk-nano-95b`) CPU AVX2 IQ kernels and TC grouped prefill; already fully present in `5f988b2`, and its shared-LUT / XOR-sign techniques in the main engine's `engine/src/kernels/cuda/iq_kernels.cu` informed the C2 direction.
- The community report on issue #10327 / Qiita article that showed the GGUF engine path and built-in MTP usage on 4×RTX 4090.
- The analysis of `warp_dot_iq3xxs` vs `warp_dot_q3k` (structural 2–4× difference: constant-bank LUT serialization + pack ALU + 1 superblock/iteration) came from a local research sub-agent run on 2026-12-20 (its note is not included here; its conclusions are summarized in `docs/root-cause.md`).
- Doctor, for the measurement plan and go/no-go decisions throughout the day.

If anything here misstates an upstream contributor's result, the PR #10138 comments and the contributors' own posts are authoritative.
