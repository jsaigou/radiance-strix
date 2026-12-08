# Qwen4 does not serve the `i4r` and `i6r` KV caches (future fix)

**Status:** not fixed. Found 2026-12-08 on the move to upstream v2.4.1. It is a missing option, not wrong output.

**What happens.** Upstream 2.4.1's `qwen4exp_fp8` accepts `--kv-cache-dtype i4r` and `i6r` (the rotated int4 and int6 caches, `abi/rad_kv_i4r.h`).
This branch's plugin refuses them when the model is declared. `i8`, `bf16` and the other formats are unaffected.

**Why.** The plugin carried onto 2.4.1 picks the attention cache format with `rad_kv_cache_dtype(ctx, RAD_BF16)`. Upstream calls
`rad_kv_cache_dtype_i4r(ctx, RAD_BF16)` there, followed by a check that the head dimension is 256. The merge kept the fork's line.

**Who it affects.** Nobody on Strix Halo: `libhalo` has no `i4r`/`i6r` kernels. The kernels are in `libr4d`, `libref` and `libavx`.

**How to see it.** `arch_test`, case `qwen4exp_serves_the_rotated_caches_and_others_refuse_them` (its only failing case).

**To fix.** In `arch/qwen4exp_fp8/qwen4exp_fp8.cpp`, restore upstream's selection and head-dimension check, then confirm that every op reading or
writing the attention cache is given the `kv_dtype` parameter (the test checks this; it has not been verified here), and run `arch_test`.
