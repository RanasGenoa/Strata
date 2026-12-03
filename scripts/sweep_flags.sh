#!/usr/bin/env bash
# ==============================================================================
# scripts/sweep_flags.sh — Bottleneck profiling & interleaved A/B flag sweep
# Target: x570-meg-linux (Ryzen 7 5800X znver3 + RX 9070 XT gfx1201 + ROCm 7.13.0)
# ==============================================================================
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
BENCH_SH="${ROOT_DIR}/scripts/bench.sh"
ROCM_ROOT="${ROCM_ROOT:-/opt/rocm-7.13.0-therock/install}"

REPS="${STRATA_SWEEP_REPS:-3}"
LENGTHS="${STRATA_SWEEP_LENGTHS:-128 2048 16384}"
SWEEP_ID="sweep_$(date +%Y%m%d_%H%M%S)"
RESULTS_DIR="${ROOT_DIR}/bench/results/znver3_gfx1201/${SWEEP_ID}"

usage() {
  cat <<'EOF'
Usage:
  scripts/sweep_flags.sh [--reps N] [--lengths "128 2048 16384"]
  scripts/sweep_flags.sh --tune-hipblaslt

Modes:
  (default)         Runs baseline + candidate flag sweeps via scripts/bench.sh and
                    compares each candidate against baseline (+1.0% threshold).
  --tune-hipblaslt  Compiles and runs terminal/tools/hip/tune_hipblaslt.cpp for
                    ROCm 7.13.0 (runtime 100400) on gfx1201 to generate an exact
                    tuning table at terminal/tools/hip/gfx1201-hipblaslt-100400.txt.
EOF
}

TUNE_ONLY=0
while [[ $# -gt 0 ]]; do
  case "$1" in
    --reps) REPS="$2"; shift 2 ;;
    --lengths) LENGTHS="$2"; shift 2 ;;
    --tune-hipblaslt) TUNE_ONLY=1; shift ;;
    -h|--help) usage; exit 0 ;;
    *) echo "Unknown argument: $1" >&2; usage; exit 2 ;;
  esac
done

if [[ "${TUNE_ONLY}" -eq 1 ]]; then
  SRC="${ROOT_DIR}/terminal/tools/hip/tune_hipblaslt.cpp"
  OUT_BIN="/tmp/tune_hipblaslt_gfx1201"
  OUT_TXT="${ROOT_DIR}/terminal/tools/hip/gfx1201-hipblaslt-100400.txt"
  if [[ ! -f "${SRC}" ]]; then
    echo "[sweep] ERROR: ${SRC} not found" >&2
    exit 1
  fi
  echo "[sweep] compiling ${SRC} with ${ROCM_ROOT}/bin/hipcc"
  "${ROCM_ROOT}/bin/hipcc" -O3 "${SRC}" -lhipblaslt -lhipblas -o "${OUT_BIN}"
  echo "[sweep] running hipBLASLt tuner (T=4096,8192,16384 across all gfx1201 shapes) -> ${OUT_TXT}"
  CASE_ARGS=()
  for T in 4096 8192 16384; do
    CASE_ARGS+=(
      --case "bf16,${T},1,2560,1"
      --case "bf16,${T},4,10240,4"
      --case "bf16,${T},48,2560,96"
      --case "bf16,${T},128,2560,128"
      --case "bf16,${T},320,10240,320"
      --case "bf16,${T},512,2560,512"
      --case "bf16,${T},2560,2560,2560"
      --case "bf16,${T},10240,320,10240"
      --case "bf16,${T},10240,2560,10240"
      --case "f16,${T},512,2560,512"
      --case "f16,${T},640,2560,640"
      --case "f16,${T},2560,640,2560"
      --case "f16,${T},2560,6144,2560"
      --case "f16,${T},6144,2560,6144"
      --case "f16,${T},10240,2560,10240"
      --case "f16,${T},12288,2560,12288"
    )
  done
  LD_LIBRARY_PATH="${ROCM_ROOT}/lib:${ROCM_ROOT}/lib64:${LD_LIBRARY_PATH:-}" \
    "${OUT_BIN}" "${CASE_ARGS[@]}" --tuning-out "${OUT_TXT}"
  echo "[sweep] DONE: set STRATA_HIPBLASLT_TUNING=${OUT_TXT}"
  exit 0
fi

mkdir -p "${RESULTS_DIR}"
export STRATA_BENCH_DIR="${RESULTS_DIR}"

echo "[sweep] ID=${SWEEP_ID} reps=${REPS} lengths=\"${LENGTHS}\""
echo "[sweep] 1) Running baseline (znver3+gfx1201 build, default prod env)"
"${BENCH_SH}" --label "00_baseline" --reps "${REPS}" --lengths "${LENGTHS}"
BASE_JSON="${RESULTS_DIR}/00_baseline/summary.json"

run_candidate() {
  local name="$1"
  shift
  echo ""
  echo "[sweep] Candidate: ${name} ($*)"
  env "$@" "${BENCH_SH}" --label "${name}" --reps "${REPS}" --lengths "${LENGTHS}" --compare "${BASE_JSON}" || true
}

# --- CPU / Host Pool A/B ---
# Verify STRATA_ZNVER3_GFX1201_OPT AVX2 multi-accumulator gain
run_candidate "01_cpu_unroll_acc_off" STRATA_IQ256_UNROLL_ACC=0
# Zen 3 (32MB shared L3) prefetch distance & pool spin-wait
run_candidate "02_cpu_prefetch_1024" STRATA_IQ_PREFETCH=1024
run_candidate "03_cpu_prefetch_4096" STRATA_IQ_PREFETCH=4096
run_candidate "04_pool_spin_500us" STRATA_POOL_SPIN_US=500

# --- GPU Prefill A/B (RDNA4 gfx1201) ---
# Fused HC upmix WMMA (newly enabled for gfx1201 in prefill/kernels.cu)
run_candidate "05_gpu_hc_upmix_on" STRATA_HC_UPMIX=1
# Force chunked WMMA GDN for chunks >= 64 (default auto threshold is 30000, unreachable at 16384 chunk cap)
run_candidate "06_gpu_gdn_chunked_on" STRATA_GDN_CHUNKED=1
# Prompt GEMM & Attention fast paths
run_candidate "07_gpu_pf_gemm_on" STRATA_PF_GEMM=1
run_candidate "08_gpu_pa_fast_on" STRATA_PA_FAST=1

# --- GPU Decode / EXPDEC A/B (from live Strata-v0220 log findings) ---
# Verify newly added IQ4_XS (type 23) gate/up EXPDEC coverage
run_candidate "09_expdec_gu23_off" STRATA_EXPDEC_GU23=0
# Enable EXPDEC for down projections: Q2_0 (42) and IQ4_NL (20)
run_candidate "10_expdec_down_q20" STRATA_EXPDEC_DOWN=1
run_candidate "11_expdec_down_q20_iq4nl" STRATA_EXPDEC_DOWN=1 STRATA_EXPDEC_D20=1
# Fused gate/up + SwiGLU + q8_1 kernel (default off on HIP; test on gfx1201)
run_candidate "12_gpu_gu_swiglu_on" STRATA_GU_SWIGLU=1

# --- PCIe / Expert Split & KV Compression A/B ---
# Live log showed auto pcie_frac = 0.40 (28.7 GB/s PCIe vs 25.9 GB/s CPU pool); sweep around 0.40
run_candidate "13_pcie_frac_035" STRATA_EXTRA_ARGS="--pcie-frac 0.35"
run_candidate "14_pcie_frac_040" STRATA_EXTRA_ARGS="--pcie-frac 0.40"
run_candidate "15_pcie_frac_045" STRATA_EXTRA_ARGS="--pcie-frac 0.45"
# Adaptive swap overlap
run_candidate "16_adapt_overlap_on" STRATA_ADAPT_OVERLAP=1
# KV k8v4 (halves V-cache bandwidth & doubles VRAM KV capacity for long context; check quality separately)
run_candidate "17_kv_k8v4" STRATA_KV_MODE=k8v4

echo ""
echo "[sweep] All candidates finished. Summaries stored in: ${RESULTS_DIR}"
