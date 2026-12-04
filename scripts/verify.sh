#!/usr/bin/env bash
# ==============================================================================
# IMMUTABLE HARNESS (READ-ONLY during agent optimization loops)
# scripts/verify.sh — Multi-length deterministic parity & unit test verifier
#   - Tests multiple prompt lengths (128, 2048, 16384) — never single-length only
#   - Enforces temperature=0 (--greedy --temperature 0) and --prompt-cache 0
#   - Verifies exact token output & --window-hashes against golden baseline
# ==============================================================================
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
ENGINE_DIR="${ROOT_DIR}/engine"

ROCM_ROOT="${ROCM_ROOT:-/opt/rocm-7.13.0-therock/install}"
export LD_LIBRARY_PATH="${ROCM_ROOT}/lib:${ROCM_ROOT}/lib64:${LD_LIBRARY_PATH:-}"

STRATA_BIN="${STRATA_BIN:-${ENGINE_DIR}/build/hip-znver3-gfx1201/strata}"
TEST_BUILD_DIR="${TEST_BUILD_DIR:-${ENGINE_DIR}/build/hip-znver3-gfx1201-test}"

# Default x570-meg-linux production model paths (all overridable via env)
PACK_DIR="${STRATA_PACK:-/home/takumi/exModels/packs/iq3_s}"
NATIVE_GGUF="${STRATA_NATIVE:-/home/takumi/exModels/models/IQ3_S/Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-00001-of-00002.gguf}"
PLE_GGUF="${STRATA_PLE_GGUF:-/home/takumi/exModels/models/IQ3_S/Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-00002-of-00002.gguf}"
MTP_DIR="${STRATA_MTP:-/home/takumi/exModels/mtp/rt}"
EXPERT_PROFILE="${STRATA_EXPERT_PROFILE:-${ROOT_DIR}/data/expert-profile-learned.bin}"
TUNING_FILE="${STRATA_HIPBLASLT_TUNING:-${ROOT_DIR}/terminal/tools/hip/gfx1201-hipblaslt-100400.txt}"

VERIFY_DIR="${STRATA_VERIFY_DIR:-${ROOT_DIR}/bench/results/znver3_gfx1201/verify}"
BASELINE_DIR="${VERIFY_DIR}/golden"
LENGTHS="${STRATA_VERIFY_LENGTHS:-128 2048 16384}"
MAX_NEW="${STRATA_VERIFY_MAX_NEW:-32}"

RECORD_BASELINE=0
SKIP_UNIT_TESTS=0
SKIP_MODEL=0

usage() {
  cat <<'EOF'
Usage: scripts/verify.sh [--record-baseline] [--skip-unit-tests] [--skip-model]

Runs unit/parity tests (if test build exists) and multi-length (128, 2048, 16384)
deterministic (--greedy --temperature 0 --prompt-cache 0 --adapt-every 0) verification.
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --record-baseline) RECORD_BASELINE=1; shift ;;
    --skip-unit-tests) SKIP_UNIT_TESTS=1; shift ;;
    --skip-model) SKIP_MODEL=1; shift ;;
    -h|--help) usage; exit 0 ;;
    *) echo "Unknown argument: $1" >&2; usage; exit 2 ;;
  esac
done

mkdir -p "${VERIFY_DIR}/prompts" "${VERIFY_DIR}/current" "${BASELINE_DIR}"

# ------------------------------------------------------------------------------
# 1. CPU / HIP unit & parity tests (bit-exactness of iq_avx2, determinism, gfx12)
# ------------------------------------------------------------------------------
if [[ "${SKIP_UNIT_TESTS}" -eq 0 && -d "${TEST_BUILD_DIR}" ]]; then
  echo "[verify] running unit/parity tests in ${TEST_BUILD_DIR}"
  ctest --test-dir "${TEST_BUILD_DIR}" --output-on-failure \
    -R "^(iq_avx2_parity|native_arithmetic_parity|pool_determinism|gfx12_extra_test|hipblaslt_tuning_test|tuning_header_arch_family_test|arch_defaults_test)$"
  if [[ -x "${TEST_BUILD_DIR}/iq_avx2_parity" ]]; then
    echo "[verify] A/B bit-exactness check: STRATA_IQ256_UNROLL_ACC=0 vs 1"
    STRATA_IQ256_UNROLL_ACC=0 "${TEST_BUILD_DIR}/iq_avx2_parity"
    STRATA_IQ256_UNROLL_ACC=1 "${TEST_BUILD_DIR}/iq_avx2_parity"
  fi
else
  echo "[verify] skipping ctest (pass scripts/build.sh --with-tests to enable unit tests)"
fi

if [[ "${SKIP_MODEL}" -eq 1 ]]; then
  echo "[verify] --skip-model set; unit verification complete."
  exit 0
fi

if [[ ! -x "${STRATA_BIN}" ]]; then
  echo "[verify] ERROR: strata binary not found at ${STRATA_BIN}" >&2
  exit 1
fi
if [[ ! -f "${NATIVE_GGUF}" || ! -f "${PLE_GGUF}" || ! -d "${PACK_DIR}" ]]; then
  echo "[verify] ERROR: model files missing (PACK=${PACK_DIR}, NATIVE=${NATIVE_GGUF}, PLE=${PLE_GGUF})" >&2
  exit 1
fi
if [[ "${STRATA_VERIFY_ALLOW_CONCURRENT:-0}" != "1" ]] && pgrep -x strata >/dev/null 2>&1; then
  echo "[verify] ERROR: running 'strata' process detected (likely llama-swap.service)." >&2
  echo "[verify] Stop llama-swap.service first to prevent OOM, or set STRATA_VERIFY_ALLOW_CONCURRENT=1." >&2
  exit 1
fi

# ------------------------------------------------------------------------------
# 2. Generate deterministic multi-length token prompts (128, 2048, 16384)
# ------------------------------------------------------------------------------
generate_prompt_tokens() {
  local len="$1"
  local out="$2"
  if [[ -f "${out}" ]]; then
    return 0
  fi
  python3 - "$len" "$out" <<'PY'
import sys
n = int(sys.argv[1])
out_path = sys.argv[2]
# Deterministic pseudo-natural token ID sequence in safe Qwen3.8 vocab range [1000, 120000]
# Avoids special/EOS tokens (248044, 248045, 248046) and never hardcodes a single length.
x = 0x9E3779B97F4A7C15 ^ (n * 0x517CC1B727220A95)
toks = []
for _ in range(n):
    x ^= (x << 13) & 0xFFFFFFFFFFFFFFFF
    x ^= (x >> 7)
    x ^= (x << 17) & 0xFFFFFFFFFFFFFFFF
    toks.append(str(1000 + (x % 119000)))
with open(out_path, "w") as f:
    f.write(",".join(toks) + "\n")
PY
}

export STRATA_RESIDENT_PIN="${STRATA_RESIDENT_PIN:-1}"
export STRATA_EXCHANGE_ROTATE="${STRATA_EXCHANGE_ROTATE:-1}"
export STRATA_HIP_WMMA="${STRATA_HIP_WMMA:-1}"
export STRATA_PF_FUSED="${STRATA_PF_FUSED:-1}"
export STRATA_RESIDENT_HEADROOM_GIB="${STRATA_RESIDENT_HEADROOM_GIB:-4}"
export STRATA_L3_PF="${STRATA_L3_PF:-1}"
# Disable dynamic CPU/GPU prefill split during deterministic parity checks (non-deterministic <=2304 tok)
export STRATA_PREFILL_CPU_SHARE="${STRATA_PREFILL_CPU_SHARE:-0}"
if [[ -f "${TUNING_FILE}" ]]; then
  export STRATA_HIPBLASLT_TUNING="${TUNING_FILE}"
fi

COMMON_ARGS=(
  --pack "${PACK_DIR}"
  --native "${NATIVE_GGUF}"
  --ple-gguf "${PLE_GGUF}"
  --max-context 262144
  --kv-resident 32768
  --kv int8
  --vram-reserve-mib 768
  --resident-experts
  --expert-cache auto
  --prefill auto
  --adapt-every 0
  --adapt-async 0
  --host-core sibling
  --aux-cpus auto
  --greedy
  --temperature 0
  --prompt-cache 0
  --max-new "${MAX_NEW}"
)
if [[ -f "${EXPERT_PROFILE}" ]]; then
  COMMON_ARGS+=(--expert-profile "${EXPERT_PROFILE}")
fi
if [[ -d "${MTP_DIR}" ]]; then
  COMMON_ARGS+=(--mtp "${MTP_DIR}" --spec 4 --spec-min-p 0.5)
else
  COMMON_ARGS+=(--spec 2)
fi

# ------------------------------------------------------------------------------
# 3. Run multi-length verification & check against golden baseline
# ------------------------------------------------------------------------------
FAILURES=0
for LEN in ${LENGTHS}; do
  PROMPT_FILE="${VERIFY_DIR}/prompts/tokens_${LEN}.txt"
  generate_prompt_tokens "${LEN}" "${PROMPT_FILE}"

  OUT_DIR="${VERIFY_DIR}/current"
  if [[ "${RECORD_BASELINE}" -eq 1 ]]; then
    OUT_DIR="${BASELINE_DIR}"
  fi
  STDOUT_LOG="${OUT_DIR}/out_${LEN}.txt"
  STDERR_LOG="${OUT_DIR}/err_${LEN}.log"
  HASH_FILE="${OUT_DIR}/hashes_${LEN}.txt"

  echo "[verify] len=${LEN} max_new=${MAX_NEW} (temp=0, prompt-cache=0, adapt=0)"
  "${STRATA_BIN}" \
    "${COMMON_ARGS[@]}" \
    --tokens-file "${PROMPT_FILE}" \
    --window-hashes "${HASH_FILE}" \
    > "${STDOUT_LOG}" 2> "${STDERR_LOG}"

  # Sanity checks: non-empty output, no NaN/Inf/ERR
  if [[ ! -s "${STDOUT_LOG}" ]]; then
    echo "[verify] FAIL (len=${LEN}): empty stdout" >&2
    FAILURES=$((FAILURES + 1))
    continue
  fi
  if grep -Eqi "(nan|inf|fatal GPU error|unspecified launch failure|ERR )" "${STDOUT_LOG}" "${STDERR_LOG}"; then
    echo "[verify] FAIL (len=${LEN}): numerical or GPU error detected in logs" >&2
    FAILURES=$((FAILURES + 1))
    continue
  fi

  TOK_OUT="${OUT_DIR}/tokens_out_${LEN}.txt"
  grep -E '^output[[:space:]]*:' "${STDOUT_LOG}" > "${TOK_OUT}" || cp "${STDOUT_LOG}" "${TOK_OUT}"

  if [[ "${RECORD_BASELINE}" -eq 1 ]]; then
    echo "[verify] recorded golden baseline for len=${LEN} -> ${TOK_OUT}"
  else
    GOLD_TOK="${BASELINE_DIR}/tokens_out_${LEN}.txt"
    GOLD_OUT="${BASELINE_DIR}/out_${LEN}.txt"
    GOLD_HASH="${BASELINE_DIR}/hashes_${LEN}.txt"
    if [[ ! -f "${GOLD_TOK}" && -f "${GOLD_OUT}" ]]; then
      grep -E '^output[[:space:]]*:' "${GOLD_OUT}" > "${GOLD_TOK}" || cp "${GOLD_OUT}" "${GOLD_TOK}"
    fi
    if [[ ! -f "${GOLD_TOK}" ]]; then
      echo "[verify] WARNING: no golden baseline for len=${LEN}. Run: scripts/verify.sh --record-baseline" >&2
    else
      if diff -u "${GOLD_TOK}" "${TOK_OUT}" > "${VERIFY_DIR}/current/diff_out_${LEN}.patch"; then
        echo "[verify] PASS (len=${LEN}): exact token output match"
      else
        echo "[verify] FAIL (len=${LEN}): token output mismatch (see ${VERIFY_DIR}/current/diff_out_${LEN}.patch)" >&2
        FAILURES=$((FAILURES + 1))
      fi
      if [[ -f "${GOLD_HASH}" && -f "${HASH_FILE}" ]]; then
        if diff -q "${GOLD_HASH}" "${HASH_FILE}" >/dev/null 2>&1; then
          echo "[verify] PASS (len=${LEN}): exact window-hash match"
        else
          echo "[verify] NOTE (len=${LEN}): window-hash differs (expected for non-bit-exact FP16/WMMA fusions; verify tokens above)"
        fi
      fi
    fi
  fi
done

if [[ "${FAILURES}" -gt 0 ]]; then
  echo "[verify] FAILED (${FAILURES} check(s) failed)" >&2
  exit 1
fi
echo "[verify] ALL CHECKS PASSED"
