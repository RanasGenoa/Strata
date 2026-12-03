# Single-Host Optimization Guide: Ryzen 7 5800X (`znver3`) + Radeon RX 9070 XT (`gfx1201`) + `IQ3_S`

This document describes the single-machine optimization workflow, implemented engine changes, and immutable benchmark/verification harness for `x570-meg-linux` running `Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S` on ROCm 7.13.0.

## 1. Target Hardware & Production Profile

- **CPU**: AMD Ryzen 7 5800X (`znver3`, 8C/16T, single CCD/CCX, 32 MB shared L3, AVX2/FMA, no AVX-512)
- **RAM**: 64 GB DDR4 2ch (~63 GB usable)
- **GPU**: AMD Radeon RX 9070 XT (`gfx1201`, RDNA4, Wave32, 16 GB VRAM, PCIe 4.0 x16 on X570)
- **Stack**: Ubuntu Server 26.04.1 LTS, ROCm 7.13.0 (`/opt/rocm-7.13.0-therock/install/lib`)
- **Model**: `Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S` (`--kv int8`, `--kv-resident 32768`, `--max-context 262144`, `--resident-experts`, `--spec 4 --spec-min-p 0.5`)

## 2. Upstream v0.2.24 `gfx1201` Defaults vs. Opt-In Candidates

Static inspection of `engine/src/core/arch_defaults.cpp`, `engine/include/strata/core/gfx12_extra.hpp`, and `engine/src/prefill/kernels.cu` shows that v0.2.24 already enables the following on Linux `gfx1201` by default:

- **Prompt**: `STRATA_GDN_HEAD=1`, `STRATA_GDN_PP=2`, `STRATA_GDN_CONVL2=1`, `STRATA_GDN_NOY=1`, `STRATA_CVEC_FUSE=1`, `STRATA_HIP_WMMA=1` (`STRATA_PA_TRIM=2`, `STRATA_PA_RPF=1`), `STRATA_SELECT_WMMA=1` (`STRATA_SELECT_ALT_MIN_TOKENS=28672`), and `STRATA_GDN_CHUNKED` auto-enabled for chunks `>= 30000` tokens.
- **Decode**: `STRATA_ATTN_LANECELL=1`, `STRATA_ATTN_MERGE_V2=1`, `STRATA_TSUM=1`, `STRATA_EXPDEC=1`, `STRATA_SMALL_UNR=3`, `STRATA_GR_Q32_G=2`, `STRATA_GR_Q8_PFS=1`, `STRATA_HEAD_MIX_MULTI=1`, `STRATA_POOL_DEP=1`.

Remaining **opt-in candidates** to sweep via `scripts/sweep_flags.sh`:
- `STRATA_HC_UPMIX=1` (now enabled on `gfx1201` via our RDNA4 WMMA implementation)
- `STRATA_GDN_CHUNKED=1` (lowers chunked WMMA GDN threshold from `30000` to `64` tokens; note FP16 operand rounding vs FP32)
- `STRATA_PF_GEMM=1`, `STRATA_PA_FAST=1`, `STRATA_ADAPT_OVERLAP=1`
- CPU tuning: `STRATA_IQ256_UNROLL_ACC=1/0`, `STRATA_IQ_PREFETCH=1024/2048/4096`, `STRATA_POOL_SPIN_US=500`
- Exact ROCm 7.13.0 hipBLASLt tuning table via `scripts/sweep_flags.sh --tune-hipblaslt`

## 3. Implemented Engine Optimizations (Branch `opt/znver3-gfx1201-iq3s`)

All changes are strictly opt-in so upstream default builds remain byte-identical:

1. **Single-Host CMake Specialization (`engine/CMakeLists.txt`, `engine/CMakePresets.json`)**
   - Added `STRATA_ZNVER3_GFX1201_OPT` (`OFF` by default). When `ON`, applies `-march=znver3 -mtune=znver3` to host C/C++ (preserving per-file `avx1`/`avx512` overrides in `cpu.cmake`) and defines `STRATA_ZNVER3_GFX1201_OPT=1`.
   - Added `hip-znver3-gfx1201` and `hip-znver3-gfx1201-test` presets targeting only `gfx1201` with `STRATA_PORTABLE=OFF`, `STRATA_Q6K_EXPERTS=OFF`, and `STRATA_BUILD_INKLING=OFF`.
2. **CPU AVX2 `IQ3_S` Multi-Accumulator Unrolling (`engine/src/kernels/cpu/iq_avx2_rows.inl`, `iq_avx2.cpp`)**
   - In `row_dot<TY, NT, EX>`, `EX=false` previously used a single `int32` accumulator (`A=1`), creating an 8-deep serial `vpmaddwd` + `vpaddd` chain per 256-value block when `NT=1` or `NT=2`.
   - Enabled `A = (NT == 1 ? 4 : NT == 2 ? 2 : 1)` when `STRATA_ZNVER3_GFX1201_OPT` is defined or `STRATA_IQ256_UNROLL_ACC=1` (`=0` disables for A/B). Because 32-bit integer addition is associative and commutative, the result is **bit-exact**.
3. **GPU RDNA4 (`gfx1200`/`gfx1201`) WMMA Support in `gr_upmix_kernel` (`engine/src/prefill/kernels.cu`)**
   - `STRATA_HC_UPMIX=1` fuses the hyper-connection up projection (`K=320`) with `gr_mix_r`, eliminating the FP32 `gated` intermediate buffer (336 MB per 8K chunk / 671 MB per 16K chunk).
   - Previously `gr_upmix_kernel` only compiled for `gfx11*` and `gr_upmix()` returned `false` on `gfx1201`. Added RDNA4 Wave32 8-element BF16/FP16 WMMA (`__builtin_amdgcn_wmma_f32_16x16x16_{bf16,f16}_w32_gfx12`, `ks + 8 * hi`, output row `t0 + 8 * hi + i`) and opened the `gr_upmix()` runtime gate for `gfx_arch_is_gfx12_wmma`.

## 4. Immutable Harness & Agent Optimization Loop Rules

During autonomous or manual kernel tuning loops:
- **DO NOT MODIFY** `scripts/build.sh`, `scripts/verify.sh`, or `scripts/bench.sh`.
- **1 hypothesis -> 1 kernel change -> `build.sh` -> `verify.sh` -> `bench.sh --compare`**.
- **Acceptance threshold**: Keep a change only if `verify.sh` passes across all sequence lengths (`128`, `2048`, `16384`) **and** `bench.sh --compare` shows **>= +1.0% median gain** with no regression on other lengths. Otherwise `git checkout -- <file>` and discard.
- **Anti-reward-hacking**: Never hardcode prompt length, KV length, or batch size; never enable prompt caching in benchmarks (`--prompt-cache 0`).

## 5. Runbook on `x570-meg-linux`

```bash
# 1. Fetch and checkout the optimization branch
git fetch origin
git checkout opt/znver3-gfx1201-iq3s

# 2. Build both release and test binaries for znver3 + gfx1201
./scripts/build.sh
./scripts/build.sh --with-tests

# 3. Record golden baseline (run once on unmodified main or with opt switches off)
./scripts/verify.sh --record-baseline

# 4. Run unit/parity + multi-length deterministic verification
./scripts/verify.sh

# 5. (Optional) Generate exact ROCm 7.13.0 hipBLASLt tuning table for gfx1201
./scripts/sweep_flags.sh --tune-hipblaslt

# 6. Run bottleneck profiling & flag sweep (3 reps x 128/2048/16384 tokens)
./scripts/sweep_flags.sh --reps 3 --lengths "128 2048 16384"
```
