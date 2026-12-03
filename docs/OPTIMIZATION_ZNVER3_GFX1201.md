# Single-Host Optimization Guide: Ryzen 7 5800X (`znver3`) + Radeon RX 9070 XT (`gfx1201`) + `IQ3_S`

This document describes the verified `llmserver` (`x570-meg-linux`) telemetry, single-machine engine optimizations, OS/GPU tuning script, and immutable benchmark/verification harness for `Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S` on ROCm 7.13.0.

## 1. Verified Hardware & Live Production Telemetry (`192.168.100.70`)

Read-only inspection of `llmserver` (`Strata-v0220`, engine `0.1.66`, `llama-swap.service`) confirmed:

- **CPU**: AMD Ryzen 7 5800X (`znver3`, 8C/16T, single CCD/CCX, L1d 256 KiB, L2 4 MiB, L3 32 MiB, max 4.85 GHz).
  - **OS state**: Scaling governor was **`powersave`** (boost=`1`), THP=`madvise`, NUMA balancing=`0`, kernel cmdline reserves `1024M` via `crashkernel=...` (usable RAM: `60.7 GiB`).
- **GPU**: AMD Radeon RX 9070 XT (`gfx1201`, 64 CU, RDNA4 Wave32, 16 GiB VRAM with full ReBAR, `PCIe 32.0 GT/s x16`).
  - **OS state**: `power_dpm_force_performance_level=auto`, `pp_power_profile_mode=0 BOOTUP_DEFAULT*` (not `COMPUTE`), `power1_cap=330W` (`max=374W`), temps under load `edge 51°C / junc 63°C / mem 78°C`.
- **ROCm**: `/opt/rocm-7.13.0-therock/install` (`hipcc`, `clang++`, `cmake`, `ninja` installed; hipBLASLt runtime version **`100400`**).
- **Live Engine Bottlenecks Observed in `strata-iq3_s.log`**:
  1. **hipBLASLt tuning bypassed**: `prefill gemm: hipBLASLt version mismatch: file=100300 runtime=100400; using hipBLASEx` — the tuning file header was `100300`, so every prefill GEMM fell back to untuned `hipBLASEx`.
  2. **`STRATA_GDN_CHUNKED` never triggered**: Prompt chunks are capped at `16384` due to RAM headroom, while the default `gfx12` auto threshold is `30000`.
  3. **`expdec` coverage gaps**: Log reported `not covered` for `gate/up type 23 (IQ4_XS)`, `down type 20 (IQ4_NL)`, and `down type 42 (Q2_0)`. (`down 20/42` already exist behind `STRATA_EXPDEC_DOWN=1` / `STRATA_EXPDEC_D20=1`; `gate/up 23` was genuinely unimplemented.)
  4. **PCIe vs. CPU pool balance**: PCIe host->device probe measured **`28.7 GB/s`** vs. CPU pool **`79 us/expert` (`25.9 GB/s`)**, auto-adjusting `pcie_frac` from `0.15` to **`0.40`**.
  5. **Long-context KV & KFD pauses**: At 176.6k tokens (`736.6 tok/s` prompt, `66.5 tok/s` decode, `80.0%` GPU expert hit rate), KV streaming read `35.8 GiB` from RAM (`95.21%` VRAM hit) and experienced a `3323 ms` KFD memory-migration pause between requests.

## 2. Implemented Engine Optimizations (Branch `opt/znver3-gfx1201-iq3s`)

All changes are opt-in so upstream default builds remain byte-identical:

1. **Single-Host CMake Specialization (`engine/CMakeLists.txt`, `engine/CMakePresets.json`)**
   - Added `STRATA_ZNVER3_GFX1201_OPT` (`OFF` default). When `ON`, applies `-march=znver3 -mtune=znver3` to host C/C++ (preserving per-file `avx1`/`avx512` overrides) and defines `STRATA_ZNVER3_GFX1201_OPT=1`.
   - Added `hip-znver3-gfx1201` and `hip-znver3-gfx1201-test` presets (`gfx1201`-only, `STRATA_PORTABLE=OFF`, `STRATA_Q6K_EXPERTS=OFF`, `STRATA_BUILD_INKLING=OFF`).
2. **CPU AVX2 `IQ3_S` Multi-Accumulator Unrolling (`engine/src/kernels/cpu/iq_avx2_rows.inl`, `iq_avx2.cpp`)**
   - Breaks the 8-deep serial `vpmaddwd`/`vpaddd` dependency chain in `row_dot<TY, NT, false>` using `A = (NT == 1 ? 4 : NT == 2 ? 2 : 1)` accumulators. Controlled by `STRATA_IQ256_UNROLL_ACC=0/1` (default ON under `STRATA_ZNVER3_GFX1201_OPT`). **Bit-exact**.
3. **GPU RDNA4 (`gfx1200`/`gfx1201`) WMMA Support in `gr_upmix_kernel` (`engine/src/prefill/kernels.cu`)**
   - Implements RDNA4 Wave32 8-element BF16/FP16 WMMA (`__builtin_amdgcn_wmma_f32_16x16x16_{bf16,f16}_w32_gfx12`) and opens `gr_upmix()` for `gfx_arch_is_gfx12_wmma`, enabling `STRATA_HC_UPMIX=1` (eliminates 336–671 MB FP32 `gated` intermediate per 8K–16K chunk).
4. **GPU `IQ4_XS` (`type 23`) Gate/Up `expdec_gu_kernel` Coverage (`engine/src/kernels/cuda/iq_kernels.cu`)**
   - Added `Split<23>::apply_u` and `EdGrid<23>` (no-op grid copy; `IQ4_XS` decodes via `kvalues_iq4nl` register permutes) and enabled `gu_type == 23` in `expdec_gu_ok()` / `expdec_gu()`.
   - Controlled by `STRATA_EXPDEC_GU23=0/1` (default ON under `STRATA_ZNVER3_GFX1201_OPT`, OFF in upstream builds). **Bit-exact** with `native_gu_multi_kernel<23>`.

## 3. Phased Optimization Plan (Maintenance Window on `llmserver`)

### Phase 0 — Zero-Code OS / GPU & hipBLASLt Fixes (Immediate Wins)
1. **CPU `performance` + GPU `COMPUTE` profile**:
   ```bash
   ./scripts/os_tune_x570.sh --status
   sudo ./scripts/os_tune_x570.sh --apply            # or --power-cap-w 350
   ```
   (Revert any time with `sudo ./scripts/os_tune_x570.sh --revert`.)
2. **Regenerate hipBLASLt tuning table for ROCm 7.13.0 (`100400`)**:
   ```bash
   ./scripts/sweep_flags.sh --tune-hipblaslt
   ```
   Writes `terminal/tools/hip/gfx1201-hipblaslt-100400.txt` matching runtime `100400`, restoring tuned prefill GEMMs.
3. *(Optional reboot)* Remove `crashkernel=...` from `/etc/default/grub` to reclaim `1 GiB` of RAM (`60.7 -> 61.7 GiB`) for PLE / KV streaming headroom.

### Phase 1 — Build, Golden Verification & Flag Sweep
```bash
# 1. Fetch & checkout branch
git fetch origin
git checkout opt/znver3-gfx1201-iq3s

# 2. Build release + test binaries for znver3 + gfx1201
./scripts/build.sh
./scripts/build.sh --with-tests

# 3. Record golden baseline & verify bit-exact parity + multi-length determinism
./scripts/verify.sh --record-baseline
./scripts/verify.sh

# 4. Run full A/B sweep (CPU unroll/prefetch, HC_UPMIX, GDN_CHUNKED, EXPDEC GU23/DOWN, GU_SWIGLU, pcie-frac, kv k8v4)
./scripts/sweep_flags.sh --reps 3 --lengths "128 2048 16384"
```

### Phase 2 — Iterative Kernel Tuning Rules
- **DO NOT MODIFY** `scripts/build.sh`, `scripts/verify.sh`, or `scripts/bench.sh` during tuning loops.
- **1 hypothesis -> 1 kernel change -> `build.sh` -> `verify.sh` -> `bench.sh --compare`**.
- Keep a change only if `verify.sh` passes across `128 / 2048 / 16384` **and** `bench.sh --compare` achieves **>= +1.0% median gain** with no regression on other lengths.
- Never enable prompt caching in benchmarks (`--prompt-cache 0`).
