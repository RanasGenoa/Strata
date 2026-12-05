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
FAST_MODE=0
SWEEP_ID="sweep_$(date +%Y%m%d_%H%M%S)"
RESULTS_DIR="${ROOT_DIR}/bench/results/znver3_gfx1201/${SWEEP_ID}"

usage() {
  cat <<'EOF'
Usage:
  scripts/sweep_flags.sh [--fast] [--reps N] [--lengths "128 2048 16384"]
  scripts/sweep_flags.sh --tune-hipblaslt

Modes:
  (default)         Runs baseline + all 17 candidate sweeps via scripts/bench.sh.
  --fast            Long-context screening mode: defaults to --lengths "16384",
                    STRATA_BENCH_WARMUP=0, --reps 1 (override with --reps 2), and
                    focuses on the 10 highest-impact long-context candidates
                    (~18-20 min at reps=1, ~38 min at reps=2).
  --tune-hipblaslt  Compiles and runs terminal/tools/hip/tune_hipblaslt.cpp for
                    ROCm 7.13.0 (runtime 100400) on gfx1201 to generate an exact
                    tuning table at terminal/tools/hip/gfx1201-hipblaslt-100400.txt.
EOF
}

TUNE_ONLY=0
USER_SET_REPS=0
USER_SET_LENGTHS=0
while [[ $# -gt 0 ]]; do
  case "$1" in
    --fast) FAST_MODE=1; shift ;;
    --reps) REPS="$2"; USER_SET_REPS=1; shift 2 ;;
    --lengths) LENGTHS="$2"; USER_SET_LENGTHS=1; shift 2 ;;
    --tune-hipblaslt) TUNE_ONLY=1; shift ;;
    -h|--help) usage; exit 0 ;;
    *) echo "Unknown argument: $1" >&2; usage; exit 2 ;;
  esac
done

if [[ "${FAST_MODE}" -eq 1 ]]; then
  if [[ "${USER_SET_LENGTHS}" -eq 0 ]]; then LENGTHS="16384"; fi
  if [[ "${USER_SET_REPS}" -eq 0 ]]; then REPS="1"; fi
  export STRATA_BENCH_WARMUP="${STRATA_BENCH_WARMUP:-0}"
fi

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
  echo "[sweep] running hipBLASLt tuner (T=4096,8192,16384 across flash_next + q4_lite gfx1201 shapes) -> ${OUT_TXT}"
  CASE_ARGS=()
  for T in 4096 8192 16384; do
    CASE_ARGS+=(
      # Qwen3.8-Flash-Next (flash_next: n_embd=2560, hc_lr=320, n_ff=640)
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
      # Qwen4-35B-A3B (q4_lite: n_embd=2048, hc_lr=256, n_ff=512, ssm_v_heads=32)
      --case "bf16,${T},1,2048,1"
      --case "bf16,${T},4,8192,4"
      --case "bf16,${T},32,2048,32"
      --case "bf16,${T},32,2048,64"
      --case "bf16,${T},128,2048,128"
      --case "bf16,${T},256,2048,256"
      --case "bf16,${T},256,8192,256"
      --case "bf16,${T},512,2048,512"
      --case "bf16,${T},2048,512,2048"
      --case "bf16,${T},2048,2048,2048"
      --case "bf16,${T},2048,4096,2048"
      --case "bf16,${T},4096,2048,4096"
      --case "bf16,${T},8192,256,8192"
      --case "bf16,${T},8192,2048,8192"
      --case "f16,${T},128,2048,128"
      --case "f16,${T},256,2048,256"
      --case "f16,${T},512,2048,512"
      --case "f16,${T},1024,2048,1024"
      --case "f16,${T},2048,512,2048"
      --case "f16,${T},2048,2048,2048"
      --case "f16,${T},2048,4096,2048"
      --case "f16,${T},4096,2048,4096"
      --case "f16,${T},8192,2048,8192"
    )
  done
  LD_LIBRARY_PATH="${ROCM_ROOT}/lib:${ROCM_ROOT}/lib64:${LD_LIBRARY_PATH:-}" \
    "${OUT_BIN}" "${CASE_ARGS[@]}" --tuning-out "${OUT_TXT}"
  echo "[sweep] DONE: set STRATA_HIPBLASLT_TUNING=${OUT_TXT}"
  exit 0
fi

mkdir -p "${RESULTS_DIR}"
export STRATA_BENCH_DIR="${RESULTS_DIR}"

echo "[sweep] ID=${SWEEP_ID} fast=${FAST_MODE} reps=${REPS} warmup=${STRATA_BENCH_WARMUP:-1} lengths=\"${LENGTHS}\""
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

if [[ "${FAST_MODE}" -eq 1 ]]; then
  # Focused long-context (16K+) screening: 10 highest-impact candidates
  run_candidate "01_gpu_hc_upmix_on" STRATA_HC_UPMIX=1
  run_candidate "02_gpu_gdn_chunked_on" STRATA_GDN_CHUNKED=1
  run_candidate "03_gpu_pf_gemm_on" STRATA_PF_GEMM=1
  run_candidate "04_gpu_pa_fast_on" STRATA_PA_FAST=1
  run_candidate "05_expdec_gu23_off" STRATA_EXPDEC_GU23=0
  run_candidate "06_expdec_down_q20" STRATA_EXPDEC_DOWN=1
  run_candidate "07_expdec_down_q20_iq4nl" STRATA_EXPDEC_DOWN=1 STRATA_EXPDEC_D20=1
  run_candidate "08_gpu_gu_swiglu_on" STRATA_GU_SWIGLU=1
  run_candidate "09_pcie_frac_040" STRATA_EXTRA_ARGS="--pcie-frac 0.40"
  run_candidate "10_kv_k8v4" STRATA_KV_MODE=k8v4
else
  # Full 17-candidate sweep
  run_candidate "01_cpu_unroll_acc_off" STRATA_IQ256_UNROLL_ACC=0
  run_candidate "02_cpu_prefetch_1024" STRATA_IQ_PREFETCH=1024
  run_candidate "03_cpu_prefetch_4096" STRATA_IQ_PREFETCH=4096
  run_candidate "04_pool_spin_500us" STRATA_POOL_SPIN_US=500
  run_candidate "05_gpu_hc_upmix_on" STRATA_HC_UPMIX=1
  run_candidate "06_gpu_gdn_chunked_on" STRATA_GDN_CHUNKED=1
  run_candidate "07_gpu_pf_gemm_on" STRATA_PF_GEMM=1
  run_candidate "08_gpu_pa_fast_on" STRATA_PA_FAST=1
  run_candidate "09_expdec_gu23_off" STRATA_EXPDEC_GU23=0
  run_candidate "10_expdec_down_q20" STRATA_EXPDEC_DOWN=1
  run_candidate "11_expdec_down_q20_iq4nl" STRATA_EXPDEC_DOWN=1 STRATA_EXPDEC_D20=1
  run_candidate "12_gpu_gu_swiglu_on" STRATA_GU_SWIGLU=1
  run_candidate "13_pcie_frac_035" STRATA_EXTRA_ARGS="--pcie-frac 0.35"
  run_candidate "14_pcie_frac_040" STRATA_EXTRA_ARGS="--pcie-frac 0.40"
  run_candidate "15_pcie_frac_045" STRATA_EXTRA_ARGS="--pcie-frac 0.45"
  run_candidate "16_adapt_overlap_on" STRATA_ADAPT_OVERLAP=1
  run_candidate "17_kv_k8v4" STRATA_KV_MODE=k8v4
fi

echo ""
echo "[sweep] All candidates finished. Summaries stored in: ${RESULTS_DIR}"
