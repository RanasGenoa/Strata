#!/usr/bin/env bash
# ==============================================================================
# scripts/os_tune_x570.sh — Safe OS & GPU tuning for x570-meg-linux (llmserver)
#   Target: Ryzen 7 5800X (znver3) + Radeon RX 9070 XT (gfx1201, amdgpu)
#   Requires sudo/root for --apply and --revert; --status is read-only.
# ==============================================================================
set -euo pipefail

CARD_PATH=""
for p in /sys/class/drm/card*/device; do
  if [[ -f "${p}/vendor" && "$(cat "${p}/vendor" 2>/dev/null || true)" == "0x1002" ]]; then
    CARD_PATH="${p}"
    break
  fi
done

HWMON_PATH=""
if [[ -n "${CARD_PATH}" ]]; then
  HWMON_PATH="$(ls -d "${CARD_PATH}"/hwmon/hwmon* 2>/dev/null | head -n 1 || true)"
fi

usage() {
  cat <<'EOF'
Usage:
  scripts/os_tune_x570.sh --status
  sudo scripts/os_tune_x570.sh --apply [--power-cap-w WATTS]
  sudo scripts/os_tune_x570.sh --revert

Actions:
  --status            Show current CPU governor, GPU DPM level, power profile,
                      power cap, temperatures, and THP setting (read-only).
  --apply             Switch CPU governor to 'performance' and RX 9070 XT
                      power_dpm_force_performance_level to 'manual' with
                      COMPUTE power profile (index auto-detected from sysfs).
                      Optionally raise power1_cap via --power-cap-w (e.g. 350).
  --revert            Restore CPU governor to 'powersave', GPU DPM to 'auto',
                      and GPU power cap to power1_cap_default.
EOF
}

MODE=""
POWER_CAP_W=""
while [[ $# -gt 0 ]]; do
  case "$1" in
    --status) MODE="status"; shift ;;
    --apply) MODE="apply"; shift ;;
    --revert) MODE="revert"; shift ;;
    --power-cap-w) POWER_CAP_W="$2"; shift 2 ;;
    -h|--help) usage; exit 0 ;;
    *) echo "Unknown argument: $1" >&2; usage; exit 2 ;;
  esac
done

if [[ -z "${MODE}" ]]; then
  usage
  exit 2
fi

require_root() {
  if [[ "${EUID}" -ne 0 ]]; then
    echo "[os_tune] ERROR: --${MODE} requires root (run with sudo)" >&2
    exit 1
  fi
}

find_compute_profile_idx() {
  local profile_file="${CARD_PATH}/pp_power_profile_mode"
  [[ -r "${profile_file}" ]] || return 1
  awk '/COMPUTE/ { gsub(/[^0-9]/, "", $1); if ($1 != "") { print $1; exit } }' "${profile_file}"
}

show_status() {
  echo "=== CPU ==="
  echo -n "Governors: "
  cat /sys/devices/system/cpu/cpu*/cpufreq/scaling_governor 2>/dev/null | sort | uniq -c | tr '\n' ' '
  echo ""
  if [[ -r /sys/devices/system/cpu/cpufreq/boost ]]; then
    echo "Boost:     $(cat /sys/devices/system/cpu/cpufreq/boost)"
  fi
  if [[ -r /sys/kernel/mm/transparent_hugepage/enabled ]]; then
    echo "THP:       $(cat /sys/kernel/mm/transparent_hugepage/enabled)"
  fi

  echo ""
  echo "=== GPU (${CARD_PATH:-not found}) ==="
  if [[ -n "${CARD_PATH}" ]]; then
    [[ -r "${CARD_PATH}/power_dpm_force_performance_level" ]] && \
      echo "DPM level: $(cat "${CARD_PATH}/power_dpm_force_performance_level")"
    if [[ -r "${CARD_PATH}/pp_power_profile_mode" ]]; then
      echo "Active profile:"
      grep '\*' "${CARD_PATH}/pp_power_profile_mode" || head -n 5 "${CARD_PATH}/pp_power_profile_mode"
    fi
    if [[ -n "${HWMON_PATH}" ]]; then
      for f in power1_average power1_cap power1_cap_default power1_cap_max; do
        if [[ -r "${HWMON_PATH}/${f}" ]]; then
          val="$(cat "${HWMON_PATH}/${f}")"
          printf "%-20s %s W\n" "${f}:" "$((val / 1000000))"
        fi
      done
    fi
  fi
}

case "${MODE}" in
  status)
    show_status
    ;;
  apply)
    require_root
    echo "[os_tune] Setting CPU scaling_governor -> performance"
    for g in /sys/devices/system/cpu/cpu*/cpufreq/scaling_governor; do
      [[ -w "${g}" ]] && echo performance > "${g}"
    done

    if [[ -n "${CARD_PATH}" && -w "${CARD_PATH}/power_dpm_force_performance_level" ]]; then
      COMPUTE_IDX="$(find_compute_profile_idx || true)"
      if [[ -n "${COMPUTE_IDX}" ]]; then
        echo "[os_tune] Setting GPU DPM -> manual, pp_power_profile_mode -> ${COMPUTE_IDX} (COMPUTE)"
        echo manual > "${CARD_PATH}/power_dpm_force_performance_level"
        echo "${COMPUTE_IDX}" > "${CARD_PATH}/pp_power_profile_mode"
      else
        echo "[os_tune] WARNING: COMPUTE profile index not found in ${CARD_PATH}/pp_power_profile_mode; skipping profile switch" >&2
      fi
    fi

    if [[ -n "${POWER_CAP_W}" && -n "${HWMON_PATH}" && -w "${HWMON_PATH}/power1_cap" ]]; then
      MAX_UW="$(cat "${HWMON_PATH}/power1_cap_max")"
      REQ_UW="$((POWER_CAP_W * 1000000))"
      if [[ "${REQ_UW}" -gt "${MAX_UW}" ]]; then
        echo "[os_tune] ERROR: requested ${POWER_CAP_W}W exceeds max $((MAX_UW / 1000000))W" >&2
        exit 1
      fi
      echo "[os_tune] Setting GPU power1_cap -> ${POWER_CAP_W}W (${REQ_UW} uW)"
      echo "${REQ_UW}" > "${HWMON_PATH}/power1_cap"
    fi

    echo ""
    show_status
    ;;
  revert)
    require_root
    echo "[os_tune] Restoring CPU scaling_governor -> powersave"
    for g in /sys/devices/system/cpu/cpu*/cpufreq/scaling_governor; do
      [[ -w "${g}" ]] && echo powersave > "${g}"
    done

    if [[ -n "${CARD_PATH}" && -w "${CARD_PATH}/power_dpm_force_performance_level" ]]; then
      echo "[os_tune] Restoring GPU DPM -> auto"
      echo auto > "${CARD_PATH}/power_dpm_force_performance_level"
    fi

    if [[ -n "${HWMON_PATH}" && -r "${HWMON_PATH}/power1_cap_default" && -w "${HWMON_PATH}/power1_cap" ]]; then
      DEF_UW="$(cat "${HWMON_PATH}/power1_cap_default")"
      echo "[os_tune] Restoring GPU power1_cap -> $((DEF_UW / 1000000))W (${DEF_UW} uW)"
      echo "${DEF_UW}" > "${HWMON_PATH}/power1_cap"
    fi

    echo ""
    show_status
    ;;
esac
