#!/usr/bin/env bash
# ==============================================================================
# IMMUTABLE HARNESS (READ-ONLY during agent optimization loops)
# scripts/bench.sh — Fixed median benchmark harness (+1.0% acceptance threshold)
#   - Enforces --prompt-cache 0, --greedy --temperature 0
#   - Captures STRATA_DECODE_TIMING=1 and STRATA_VERIFY_PROFILE=1
#   - Measures multiple sequence lengths (128, 2048, 16384), reports median & IQR
# ==============================================================================
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
ENGINE_DIR="${ROOT_DIR}/engine"

ROCM_ROOT="${ROCM_ROOT:-/opt/rocm-7.13.0-therock/install}"
export LD_LIBRARY_PATH="${ROCM_ROOT}/lib:${ROCM_ROOT}/lib64:${LD_LIBRARY_PATH:-}"

STRATA_BIN="${STRATA_BIN:-${ENGINE_DIR}/build/hip-znver3-gfx1201/strata}"
PACK_DIR="${STRATA_PACK:-/home/takumi/exModels/packs/iq3_s}"
NATIVE_GGUF="${STRATA_NATIVE:-/home/takumi/exModels/models/IQ3_S/Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-00001-of-00002.gguf}"
PLE_GGUF="${STRATA_PLE_GGUF:-/home/takumi/exModels/models/IQ3_S/Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-00002-of-00002.gguf}"
MTP_DIR="${STRATA_MTP:-/home/takumi/exModels/mtp/rt}"
EXPERT_PROFILE="${STRATA_EXPERT_PROFILE:-${ROOT_DIR}/data/expert-profile-learned.bin}"
CVEC_FILE="${STRATA_CVEC:-}"
TUNING_FILE="${STRATA_HIPBLASLT_TUNING:-${ROOT_DIR}/terminal/tools/hip/gfx1201-hipblaslt-100400.txt}"
KV_MODE="${STRATA_KV_MODE:-int8}"
VRAM_RESERVE_MIB="${STRATA_VRAM_RESERVE_MIB:-384}"
SPEC_N="${STRATA_SPEC:-4}"
SPEC_MIN_P="${STRATA_SPEC_MIN_P:-0.5}"
PCIE_FRAC="${STRATA_PCIE_FRAC:-0.30}"
ALLOW_CONCURRENT="${STRATA_BENCH_ALLOW_CONCURRENT:-0}"
EXTRA_ARGS_STR="${STRATA_EXTRA_ARGS:-}"

RESULTS_ROOT="${STRATA_BENCH_DIR:-${ROOT_DIR}/bench/results/znver3_gfx1201}"
LENGTHS="${STRATA_BENCH_LENGTHS:-128 2048 16384}"
REPS="${STRATA_BENCH_REPS:-5}"
WARMUP="${STRATA_BENCH_WARMUP:-1}"
MAX_NEW="${STRATA_BENCH_MAX_NEW:-128}"
LABEL="${STRATA_BENCH_LABEL:-run_$(date +%Y%m%d_%H%M%S)}"
COMPARE_JSON=""
MIN_GAIN_PCT="${STRATA_MIN_GAIN_PCT:-1.0}"

usage() {
  cat <<'EOF'
Usage: scripts/bench.sh [--label NAME] [--reps N] [--lengths "128 2048 16384"] [--compare BASELINE.json]

Runs warm-up + N timed iterations per prompt length with --prompt-cache 0,
STRATA_DECODE_TIMING=1, STRATA_VERIFY_PROFILE=1, and computes median tok/s.
With --compare, checks whether median gain meets the +1.0% acceptance threshold.
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --label) LABEL="$2"; shift 2 ;;
    --reps) REPS="$2"; shift 2 ;;
    --lengths) LENGTHS="$2"; shift 2 ;;
    --max-new) MAX_NEW="$2"; shift 2 ;;
    --compare) COMPARE_JSON="$2"; shift 2 ;;
    -h|--help) usage; exit 0 ;;
    *) echo "Unknown argument: $1" >&2; usage; exit 2 ;;
  esac
done

if [[ ! -x "${STRATA_BIN}" ]]; then
  echo "[bench] ERROR: strata binary not found at ${STRATA_BIN}" >&2
  exit 1
fi
if [[ ! -f "${NATIVE_GGUF}" || ! -f "${PLE_GGUF}" || ! -d "${PACK_DIR}" ]]; then
  echo "[bench] ERROR: model files missing (PACK=${PACK_DIR}, NATIVE=${NATIVE_GGUF}, PLE=${PLE_GGUF})" >&2
  exit 1
fi
if [[ "${ALLOW_CONCURRENT}" != "1" ]] && pgrep -x strata >/dev/null 2>&1; then
  echo "[bench] ERROR: running 'strata' process detected (likely llama-swap.service)." >&2
  echo "[bench] Stop llama-swap.service first to prevent OOM & benchmark noise, or set STRATA_BENCH_ALLOW_CONCURRENT=1." >&2
  exit 1
fi

RUN_DIR="${RESULTS_ROOT}/${LABEL}"
PROMPT_DIR="${RESULTS_ROOT}/prompts"
mkdir -p "${RUN_DIR}" "${PROMPT_DIR}"
{
  echo "date=$(date -Iseconds)"
  echo "pcie_frac=${PCIE_FRAC} vram_reserve_mib=${VRAM_RESERVE_MIB} spec=${SPEC_N} spec_min_p=${SPEC_MIN_P} kv=${KV_MODE}"
  if [[ -f "${EXPERT_PROFILE}" ]]; then
    echo "expert_profile=${EXPERT_PROFILE}"
    sha256sum "${EXPERT_PROFILE}" 2>/dev/null || shasum -a 256 "${EXPERT_PROFILE}" 2>/dev/null || true
  fi
} > "${RUN_DIR}/env_snapshot.txt"

# Production env defaults (respect caller overrides for A/B sweeps)
export STRATA_RESIDENT_PIN="${STRATA_RESIDENT_PIN:-1}"
export STRATA_EXCHANGE_ROTATE="${STRATA_EXCHANGE_ROTATE:-1}"
export STRATA_HIP_WMMA="${STRATA_HIP_WMMA:-1}"
export STRATA_PF_FUSED="${STRATA_PF_FUSED:-1}"
export STRATA_RESIDENT_HEADROOM_GIB="${STRATA_RESIDENT_HEADROOM_GIB:-4}"
export STRATA_ROUTE_TAIL_SKIP="${STRATA_ROUTE_TAIL_SKIP:-7}"
export STRATA_L3_PF="${STRATA_L3_PF:-1}"
export STRATA_IQ256_UNROLL_ACC="${STRATA_IQ256_UNROLL_ACC:-1}"
export STRATA_EXPDEC_GU23="${STRATA_EXPDEC_GU23:-1}"
export STRATA_HC_UPMIX="${STRATA_HC_UPMIX:-1}"
export STRATA_DECODE_TIMING="${STRATA_DECODE_TIMING:-1}"
export STRATA_VERIFY_PROFILE="${STRATA_VERIFY_PROFILE:-1}"
if [[ -f "${TUNING_FILE}" ]]; then
  export STRATA_HIPBLASLT_TUNING="${TUNING_FILE}"
fi

COMMON_ARGS=(
  --pack "${PACK_DIR}"
  --native "${NATIVE_GGUF}"
  --ple-gguf "${PLE_GGUF}"
  --max-context 262144
  --kv-resident 32768
  --kv "${KV_MODE}"
  --vram-reserve-mib "${VRAM_RESERVE_MIB}"
  --pcie-frac "${PCIE_FRAC}"
  --resident-experts
  --expert-cache auto
  --prefill auto
  --adapt-async 1
  --adapt-swaps 96
  --host-core sibling
  --aux-cpus auto
  --greedy
  --temperature 0
  --prompt-cache 0
  --stats
  --max-new "${MAX_NEW}"
)
if [[ -f "${EXPERT_PROFILE}" ]]; then
  COMMON_ARGS+=(--expert-profile "${EXPERT_PROFILE}")
fi
if [[ -d "${MTP_DIR}" ]]; then
  COMMON_ARGS+=(--mtp "${MTP_DIR}" --spec "${SPEC_N}" --spec-min-p "${SPEC_MIN_P}")
fi
if [[ -n "${CVEC_FILE}" && -f "${CVEC_FILE}" ]]; then
  COMMON_ARGS+=(--control-vector-scaled "${CVEC_FILE}:1.0" --control-vector-layer-range 4 44 --cvec-mode project --cvec-dir per-layer)
fi
if [[ -n "${EXTRA_ARGS_STR}" ]]; then
  # shellcheck disable=SC2206
  EXTRA_ARGS_ARR=(${EXTRA_ARGS_STR})
  COMMON_ARGS+=("${EXTRA_ARGS_ARR[@]}")
fi

generate_prompt_tokens() {
  local len="$1"
  local out="$2"
  [[ -f "${out}" ]] && return 0
  python3 - "$len" "$out" <<'PY'
import sys
n = int(sys.argv[1])
out_path = sys.argv[2]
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

RAW_TSV="${RUN_DIR}/raw.tsv"
printf "length\trep\twall_s\tprompt_tps\tdecode_tps\tpool_gb\tlog_file\n" > "${RAW_TSV}"

for LEN in ${LENGTHS}; do
  PROMPT_FILE="${PROMPT_DIR}/tokens_${LEN}.txt"
  generate_prompt_tokens "${LEN}" "${PROMPT_FILE}"

  TOTAL=$((WARMUP + REPS))
  for ((i = 1; i <= TOTAL; i++)); do
    TAG="rep${i}"
    if [[ "${i}" -le "${WARMUP}" ]]; then
      TAG="warmup${i}"
    fi
    LOG_FILE="${RUN_DIR}/len${LEN}_${TAG}.log"
    echo "[bench] label=${LABEL} len=${LEN} ${TAG}/${TOTAL} ..."
    T0=$(python3 -c 'import time; print(time.perf_counter())')
    "${STRATA_BIN}" "${COMMON_ARGS[@]}" --tokens-file "${PROMPT_FILE}" > "${LOG_FILE}" 2>&1
    T1=$(python3 -c 'import time; print(time.perf_counter())')

    if [[ "${i}" -gt "${WARMUP}" ]]; then
      python3 - "${LEN}" "$((i - WARMUP))" "${T0}" "${T1}" "${LOG_FILE}" "${RAW_TSV}" <<'PY'
import re, sys
length, rep, t0, t1, log_path, tsv_path = sys.argv[1:]
wall = float(t1) - float(t0)
text = open(log_path, errors="replace").read()

# Parse exact prompt, decode tok/s, and CPU pool GB/s from Strata --stats output
prompt_tps = ""
decode_tps = ""
pool_gb = ""
m_p = re.search(r"^prefill\s+\d+\s+tokens\s+in\s+[0-9.]+\s+ms\s+->\s+([0-9.]+)\s+tok/s", text, re.M)
if m_p:
    prompt_tps = m_p.group(1)
m_d = re.search(r"^decode\s+\d+\s+tokens\s+in\s+[0-9.]+\s+ms\s+->\s+([0-9.]+)\s+tok/s", text, re.M)
if m_d:
    decode_tps = m_d.group(1)
m_gb = re.search(r"^pool multi.*?([0-9.]+)\s+GB/s", text, re.M)
if m_gb:
    pool_gb = m_gb.group(1)

with open(tsv_path, "a") as f:
    f.write(f"{length}\t{rep}\t{wall:.4f}\t{prompt_tps}\t{decode_tps}\t{pool_gb}\t{log_path}\n")
PY
    fi
  done
done

SUMMARY_JSON="${RUN_DIR}/summary.json"
python3 - "${RAW_TSV}" "${SUMMARY_JSON}" "${LABEL}" "${COMPARE_JSON}" "${MIN_GAIN_PCT}" <<'PY'
import json, statistics, sys
tsv_path, json_path, label, cmp_path, min_gain = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4], float(sys.argv[5])
by_len = {}
with open(tsv_path) as f:
    next(f)
    for line in f:
        parts = line.rstrip("\n").split("\t")
        if len(parts) == 7:
            length, rep, wall, ptps, dtps, pgb, logf = parts
        else:
            length, rep, wall, ptps, dtps, logf = parts
            pgb = ""
        d = by_len.setdefault(length, {"wall_s": [], "prompt_tps": [], "decode_tps": [], "pool_gb": []})
        d["wall_s"].append(float(wall))
        if ptps: d["prompt_tps"].append(float(ptps))
        if dtps: d["decode_tps"].append(float(dtps))
        if pgb: d["pool_gb"].append(float(pgb))

def stats(vals):
    if not vals:
        return None
    s = sorted(vals)
    med = statistics.median(s)
    q1 = s[len(s)//4]
    q3 = s[(3*len(s))//4]
    return {"median": round(med, 3), "min": round(s[0], 3), "max": round(s[-1], 3), "iqr": round(q3 - q1, 3), "n": len(s)}

summary = {"label": label, "results": {}}
print(f"\n=== Benchmark Summary: {label} ===")
print(f"{'Len':>7} | {'Prompt (tok/s)':>14} | {'Decode (tok/s)':>14} | {'Pool (GB/s)':>11} | {'Wall (s)':>8}")
print("-" * 68)
for length in sorted(by_len.keys(), key=int):
    r = {k: stats(v) for k, v in by_len[length].items()}
    summary["results"][length] = r
    p_s = f"{r['prompt_tps']['median']:.2f}" if r["prompt_tps"] else "N/A"
    d_s = f"{r['decode_tps']['median']:.2f}" if r["decode_tps"] else "N/A"
    g_s = f"{r['pool_gb']['median']:.2f}" if r["pool_gb"] else "N/A"
    w_s = f"{r['wall_s']['median']:.2f}" if r["wall_s"] else "N/A"
    print(f"{length:>7} | {p_s:>14} | {d_s:>14} | {g_s:>11} | {w_s:>8}")

with open(json_path, "w") as f:
    json.dump(summary, f, indent=2)
print(f"\nSaved: {json_path}")

if cmp_path:
    base = json.load(open(cmp_path))
    print(f"\n=== Comparison vs {base.get('label', cmp_path)} (threshold: +{min_gain:.1f}%) ===")
    any_accept = False
    any_regress = False
    for length in sorted(summary["results"].keys(), key=int):
        if length not in base.get("results", {}):
            continue
        cur_r = summary["results"][length]
        bas_r = base["results"][length]
        for metric in ("prompt_tps", "decode_tps"):
            if cur_r.get(metric) and bas_r.get(metric):
                c = cur_r[metric]["median"]
                b = bas_r[metric]["median"]
                pct = ((c - b) / b) * 100.0 if b > 0 else 0.0
                verdict = "ACCEPT" if pct >= min_gain else ("REGRESS" if pct <= -min_gain else "NOISE")
                if verdict == "ACCEPT": any_accept = True
                if verdict == "REGRESS": any_regress = True
                print(f"  len={length:>5} {metric:<10}: {b:8.2f} -> {c:8.2f} ({pct:+6.2f}%) [{verdict}]")
    if any_regress:
        print("VERDICT: REJECT (regression detected)")
        sys.exit(2)
    elif any_accept:
        print("VERDICT: ACCEPT (>= +1.0% median gain)")
    else:
        print("VERDICT: DISCARD (< +1.0% median gain)")
PY
