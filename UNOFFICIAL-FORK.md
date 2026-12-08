# About this unofficial fork

**This is an unofficial fork of Radiance. The original is at <https://codeberg.org/StillDeadcode/radiance>**
(author: Deadcode / StillDeadcode; project site <https://radiance.stilldeadco.de/>). Use the original for releases,
documentation, support and bug reports. This fork is not affiliated with or endorsed by the original author.

All credit for Radiance belongs to Deadcode and the radiance contributors listed in [`NOTICE`](NOTICE).

## Branch `radiance-2x-port`: the kernel work on upstream 2.4.1

This branch is the original's [`v2.4.1`](https://codeberg.org/StillDeadcode/radiance) (commit `fe12b49a`) with this fork's kernel, format,
architecture-plugin and tooling work carried onto it, including the Qwen4-35B-A3B work. It is published as **snapshot commits** on top of this fork's
history; the original's own per-commit history, and its authors, are in the original repository. All credit for the 2.x engine belongs to Deadcode and
the radiance contributors (see [`NOTICE`](NOTICE)). The Haru work on this fork's `main` is **not** included.

**Three data files are left out.** `data/flint-zero-bias.safetensors` (an all-zero tensor the Flint conversion recipes pass to `rad-convert --add`),
`data/vectors/inkling2-control-vector.gguf` and `tests/data/golden/inkling2_vision_tiny.safetensors` (a test fixture) are not published here, because this
repository's push guard does not publish tensor files. Take them from the original at the commit above. The build skips the Inkling2 control vector
when it is absent, which is this branch's one change to the build.

**Identifiers that moved** relative to the 1.17-based fork (upstream 2.x had taken the same numbers; its meanings are kept): routed-expert formats IQ4_NL,
Q5_0, Q2_0, IQ3_XXS, IQ2_S, `w3nl64a8h` and IQ4_XS are 13 to 19 (were 10 to 16); the kernel template value of the 3-bit codebook is `W4 = 12` (was 5);
its interleave mode bit is 7 (was 5). 2.x takes its settings from a YAML file (`radiance --config FILE`), and the packed KV caches (`fp8_v4`, `k6_v4`)
no longer exist: use `i8`.

**What was tested** (Strix Halo, gfx1151, ROCm 10.1, one GPU):

- A full build of every target succeeds.
- **The host test suite does not pass.** 14 of 251 tests fail (GPU and speed tests excluded). Five of those also fail on unmodified v2.4.1
  (`gbnf_test_shard1`, `kbench_test`, `kbench_mutant_test`, `mm_test`, `oot_plugins`). **Nine fail only here:**
  `arch_test`, `checkpoint_test`, `convert_test`, `engine_e2e_test`, `ernie55_test`, `ernie55_ffn_test`, `ernie55_dspark_test`, `nemotronh_test`,
  `qwen3vl_arch_test`. Among them are Qwen3 embedding and reranker conversion and a GGUF import. Do not rely on those areas from this branch.
  Only `arch_test` has been looked into: Qwen4 does not offer the `i4r`/`i6r` KV caches, a missing option to be fixed later
  ([`fork-notes/09-qwen4-rotated-kv-caches-not-served.md`](fork-notes/09-qwen4-rotated-kv-caches-not-served.md)).
The results below were measured on the same source **before** the last three build fixes (duplicate lines left by the merge, in `libavx` and an MTP
header; no GPU kernel changed). They were not repeated afterwards.

- `halo_selftest`: 14,306 passed, 341 skipped, 0 failed. `quant_ggml_test`: 438 checks, 0 failures.
- Qwen4-35B-A3B (a W4NL64 container): in daily use on this build; images and a short video were checked through the OpenAI-compatible API.
- Qwen4-35B-A3B re-quantised to IQ4_XS: loads and answers, with identical bytes across repeats, after a fix to the `split` operand of the IQ4_XS routed GEMM.
- Qwen3.6-35B-A3B (IQ8R): 8 of 8 outputs identical to the earlier 2.x build.
- Qwen3.8-Flash-Next: plans completely (all operations and weights resolve). It was **not** re-run end to end on this snapshot.

**Not tested:** quality benchmarks on this snapshot, other containers, GGUF import for the Qwen4 architecture (not supported), multiple GPUs, other GPUs,
long soaks. The measurements published for the previous snapshot (commit `e3374ff0`, tag `strix-halo-2x-r1`) were not repeated.

## Why this fork exists

We run Radiance on AMD Strix Halo (Ryzen AI MAX+ 395, Radeon 8060S, gfx1151) and found some bugs while evaluating it.
We fixed two and wrote up the others, then went on to add the kernels, formats and tooling needed to serve Unsloth-Dynamic-style, mixed-precision
models on that hardware. We did not want to create an account on Codeberg to file the bugs, so instead of keeping the work private we publish it here. Nothing here is meant to compete with or replace the original; if the original author
wants any of it, they are welcome to take it (it is Apache-2.0), and this fork can then be dropped.

## What is different from the original

| Branch | Contents |
|---|---|
| `main` | An exact mirror of the original's `main`, including all release tags. Never committed to. |
| `unofficial-fixes` (default) | The original at commit `451b136` (2026-11-05, which is `v1.17.0` plus 58 later commits) **plus** the changes below. |
| `kernel-full` | The same history the default branch now carries (kept as a named reference for the kernel work). |

Changes on `unofficial-fixes`, relative to the original:

1. **Bug fix:** `libhalo/halo_attn_decode_h256_gqa6.hip` — MTP speculation at depth 3 aborted on Strix Halo with
   "scratch buffer absent or too small". The declare-time scratch sizing now also sweeps `q_len`. Details and verification:
   [`fork-notes/01-libhalo-mtp-depth3-scratch-undersized.md`](fork-notes/01-libhalo-mtp-depth3-scratch-undersized.md).
2. **Bug fix:** `libhalo/halo_attn_prefill_h256_gqa6.hip` — a mixed step (decoding rows plus two or more prefill chunks) silently overwrote the
   decoding sequence's attention output with stale scratch, giving degenerate answers in roughly 10-25% of concurrent requests. The split-KV merge
   now skips rows outside its launch's own sequence range. Details and verification:
   [`fork-notes/05-libhalo-prefill-merge-corrupts-decode-rows.md`](fork-notes/05-libhalo-prefill-merge-corrupts-decode-rows.md).
3. **Kernels and formats for mixed-precision models** (about 75 commits): a 3-bit routed-expert codebook (`w3nl64a8h`); unrotated expert GEMMs for IQ3_XXS,
   IQ2_S, IQ4_NL, IQ4_XS, Q5_0 and Q2_0; Q8_0 and Q6_K dense kernels; IQ4_XS and IQ4_NL embedding gathers; a faster MoE decode kernel (1.1x to 1.4x on the
   expert kernel); per-layer mixed-format support in the `qwen4exp_fp8` plugin; and a lossless GGUF import plugin for Qwen3.6. Details and measurements:
   [`docs/FORK-KERNELS.md`](docs/FORK-KERNELS.md).
4. **Tooling** to build `.rad` containers from bf16 weights with an Unsloth Dynamic GGUF as the format map (`tools/ud_map`, `tools/ud_repack`,
   `tools/q6k_bench`) and the recipes for the containers we built: [`docs/RAD-FILES.md`](docs/RAD-FILES.md).
5. **Documentation for Strix Halo**: [`docs/STRIX-HALO.md`](docs/STRIX-HALO.md) (platform, unified-memory behaviour, measured results).
6. This notice (`README.md` banner, this file, `docs/STRIX-HALO.md`, `docs/FORK-KERNELS.md`, `docs/RAD-FILES.md` and the `fork-notes/` folder).

The complete list of changed and added files is `git diff --stat 451b136..HEAD`. Changed source files are Apache-2.0 like the originals; the commit
history is the record of who changed what and when.

Bugs we found but did **not** fix (descriptions only): [`fork-notes/`](fork-notes/).

## What was tested, and what was not

- Hardware: AMD Ryzen AI MAX+ 395 (Radeon 8060S, gfx1151), 123 GB unified memory, Linux 7.2.11, `amdgpu.cwsr_enable=1`.
- Toolchain: ROCm 10.1.0 (HIP 7.16, clang 23). The older ROCm 7.1 packages did not compile `libr3d`.
- Models: the bug fixes were checked on `qwen3.6-35b-a3b-fp8.rad` (Qwen3.6-35B-A3B, FP8, MTP) at speculation depths 2-8, with FP8 and bf16 KV caches.
  The kernel and format work was exercised on Qwen3.6-35B-A3B (W4/W5 experts), Qwen3.8-27B (FP8) and Qwen3.8-Flash-Next (three containers, 84-87 GiB);
  see [`docs/STRIX-HALO.md`](docs/STRIX-HALO.md). Run with `RADIANCE_KERNELS=libhalo` (see fork-notes/02).
- Not tested: other GPUs, multi-GPU, the `v1.17.0` tag itself, long soaks, image/video/audio models, an absolute FP8/bf16 quality baseline for Flash-Next.

No warranty, as in the Apache-2.0 license. For anything beyond the changes above, the original project is the reference.

## Building (Strix Halo / gfx1151)

```
export ROCM_PATH=/path/to/rocm-10.1 PATH=$ROCM_PATH/bin:$PATH LD_LIBRARY_PATH=$ROCM_PATH/lib
cmake -S . -B build -G Ninja -DRAD_GPU_TARGETS=gfx1151 -DCMAKE_PREFIX_PATH=$ROCM_PATH && cmake --build build -j8
RADIANCE_HOME=$PWD/build/radiance_home RADIANCE_KERNELS=libhalo build/bin/radiance --model <file.rad> ...
```

The engine refuses to start unless `amdgpu.cwsr_enable=1`. The original's own README has the full instructions.

## Licensing

Apache-2.0, same as the original. [`LICENSE`](LICENSE) and [`NOTICE`](NOTICE) are unchanged. As in the original, two parts carry their
own terms: `core/server/systemone.cpp` includes text under the LFM Open License v1.0 (`core/server/LICENSE.lfm`, which limits commercial
use) and `data/vectors/` carries the Qwen community license. Model weights keep the license of the model they were converted from.
Apache-2.0 section 4(b) asks for a prominent notice of changed files: this file, the README banner and `git diff --stat 451b136..HEAD` are that notice.

## Contact

Issues with this fork's changes: the Issues tab of this repository. Anything about Radiance itself: the original project on Codeberg.
