#!/usr/bin/env bash
# ==============================================================================
# IMMUTABLE HARNESS (READ-ONLY during agent optimization loops)
# scripts/build.sh — Single-host build for Ryzen 7 5800X (znver3) + RX 9070 XT (gfx1201)
# ==============================================================================
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
ENGINE_DIR="${ROOT_DIR}/engine"

ROCM_ROOT="${ROCM_ROOT:-/opt/rocm-7.13.0-therock/install}"
if [[ ! -d "${ROCM_ROOT}" && -d "/opt/rocm" ]]; then
  ROCM_ROOT="/opt/rocm"
fi

HIP_CXX="${HIP_CXX:-${ROCM_ROOT}/llvm/bin/clang++}"
if [[ ! -x "${HIP_CXX}" && -x "${ROCM_ROOT}/bin/hipcc" ]]; then
  HIP_CXX="${ROCM_ROOT}/bin/hipcc"
fi

PRESET="${STRATA_PRESET:-hip-znver3-gfx1201}"
WITH_TESTS=0
CLEAN=0
JOBS="${STRATA_JOBS:-$(nproc 2>/dev/null || sysctl -n hw.ncpu 2>/dev/null || echo 8)}"

usage() {
  cat <<'EOF'
Usage: scripts/build.sh [--q4-lite] [--with-tests] [--clean] [--preset NAME]

Builds the single-host znver3 + gfx1201 Strata HIP engine.
  --q4-lite      Build Qwen4-35B-A3B (q4_lite geometry) into engine/build/hip-znver3-gfx1201-q4-lite/strata
  --with-tests   Build release + parity unit test targets (hip-znver3-gfx1201-test)
Environment overrides:
  ROCM_ROOT      ROCm install prefix (default: /opt/rocm-7.13.0-therock/install)
  HIP_CXX        HIP compiler path (default: $ROCM_ROOT/llvm/bin/clang++)
  STRATA_PRESET  CMake preset (default: hip-znver3-gfx1201)
  STRATA_JOBS    Parallel build jobs (default: nproc)
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --q4-lite) PRESET="hip-znver3-gfx1201-q4-lite"; shift ;;
    --with-tests) WITH_TESTS=1; PRESET="hip-znver3-gfx1201-test"; shift ;;
    --clean) CLEAN=1; shift ;;
    --preset) PRESET="$2"; shift 2 ;;
    -h|--help) usage; exit 0 ;;
    *) echo "Unknown argument: $1" >&2; usage; exit 2 ;;
  esac
done

export ROCM_PATH="${ROCM_ROOT}"
export HIP_PATH="${ROCM_ROOT}"
export PATH="${ROCM_ROOT}/bin:${ROCM_ROOT}/llvm/bin:${PATH}"
export LD_LIBRARY_PATH="${ROCM_ROOT}/lib:${ROCM_ROOT}/lib64:${LD_LIBRARY_PATH:-}"

BUILD_DIR="${ENGINE_DIR}/build/${PRESET}"
if [[ "${CLEAN}" -eq 1 && -d "${BUILD_DIR}" ]]; then
  echo "[build] removing ${BUILD_DIR}"
  rm -rf "${BUILD_DIR}"
fi

echo "[build] preset=${PRESET} rocm=${ROCM_ROOT} hip_cxx=${HIP_CXX} jobs=${JOBS}"

CMAKE_EXTRA_ARGS=()
if [[ -x "${HIP_CXX}" ]]; then
  CMAKE_EXTRA_ARGS+=("-DCMAKE_HIP_COMPILER=${HIP_CXX}")
fi
if [[ -d "${ROCM_ROOT}" ]]; then
  CMAKE_EXTRA_ARGS+=("-DCMAKE_PREFIX_PATH=${ROCM_ROOT}")
fi

cmake --preset "${PRESET}" -S "${ENGINE_DIR}" "${CMAKE_EXTRA_ARGS[@]}"
if [[ "${WITH_TESTS}" -eq 1 ]]; then
  cmake --build "${BUILD_DIR}" --parallel "${JOBS}" --target \
    strata \
    iq_avx2_parity \
    native_arithmetic_parity \
    pool_determinism \
    gfx12_extra_test \
    hipblaslt_tuning_test \
    tuning_header_arch_family_test \
    arch_defaults_test \
    iq_multi_parity
else
  cmake --build "${BUILD_DIR}" --parallel "${JOBS}" --target strata
fi

BIN_PATH="${BUILD_DIR}/strata"
if [[ ! -x "${BIN_PATH}" ]]; then
  echo "[build] ERROR: expected binary not found at ${BIN_PATH}" >&2
  exit 1
fi

echo "[build] OK: ${BIN_PATH}"
"${BIN_PATH}" --version || true
if [[ "${WITH_TESTS}" -eq 1 ]]; then
  echo "[build] test targets built in ${BUILD_DIR}"
fi
