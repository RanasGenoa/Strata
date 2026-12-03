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
                    ROCm 7.13.0 on gfx1201 to generate an exact tuning table.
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
  OUT_TXT="${ROOT_DIR}/terminal/tools/hip/gfx1201-hipblaslt-rocm713.txt"
  if [[ ! -f "${SRC}" ]]; then
    echo "[sweep] ERROR: ${SRC} not found" >&2
    exit 1
  fi
  echo "[sweep] compiling ${SRC} with ${ROCM_ROOT}/bin/hipcc"
  "${ROCM_ROOT}/bin/hipcc" -O3 "${SRC}" -lhipblaslt -o "${OUT_BIN}"
  echo "[sweep] running hipBLASLt tuner -> ${OUT_TXT}"
  LD_LIBRARY_PATH="${ROCM_ROOT}/lib:${ROCM_ROOT}/lib64:${LD_LIBRARY_PATH:-}" \
    "${OUT_BIN}" > "${OUT_TXT}"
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

# Candidate 1: CPU AVX2 multi-accumulator A/B (verifies STRATA_ZNVER3_GFX1201_OPT CPU gain)
run_candidate "01_cpu_unroll_acc_off" STRATA_IQ256_UNROLL_ACC=0

# Candidate 2: CPU IQ prefetch distance sweep for Zen 3 (32MB shared L3)
run_candidate "02_cpu_prefetch_1024" STRATA_IQ_PREFETCH=1024
run_candidate "03_cpu_prefetch_4096" STRATA_IQ_PREFETCH=4096

# Candidate 3: CPU pool spin-wait (reduce wake-up jitter on 8C/16T single CCD)
run_candidate "04_pool_spin_500us" STRATA_POOL_SPIN_US=500

# Candidate 4: RDNA4 gfx1201 fused HC upmix WMMA (newly enabled in kernels.cu)
run_candidate "05_gpu_hc_upmix_on" STRATA_HC_UPMIX=1

# Candidate 5: Force chunked WMMA GDN for all chunks >= 64 (vs default >= 30000 on gfx12)
run_candidate "06_gpu_gdn_chunked_on" STRATA_GDN_CHUNKED=1

# Candidate 6: Prompt GEMM & Attention fast paths
run_candidate "07_gpu_pf_gemm_on" STRATA_PF_GEMM=1
run_candidate "08_gpu_pa_fast_on" STRATA_PA_FAST=1

# Candidate 7: Adaptive swap overlap
run_candidate "09_adapt_overlap_on" STRATA_ADAPT_OVERLAP=1

echo ""
echo "[sweep] All candidates finished. Summaries stored in: ${RESULTS_DIR}"
