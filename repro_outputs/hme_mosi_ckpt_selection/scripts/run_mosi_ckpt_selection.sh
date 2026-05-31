#!/usr/bin/env bash

set -u

PROJECT_ROOT="/root/rivermind-data/HME"
OUTPUT_ROOT="${PROJECT_ROOT}/repro_outputs/hme_mosi_ckpt_selection"
LOG_DIR="${OUTPUT_ROOT}/logs"
DRY_RUN=0
INCLUDE_D96=0

for arg in "$@"; do
  case "${arg}" in
    --dry-run|-n)
      DRY_RUN=1
      ;;
    --include-d96)
      INCLUDE_D96=1
      ;;
    *)
      echo "[WARN] Unknown argument: ${arg}"
      ;;
  esac
done

cd "${PROJECT_ROOT}" || {
  echo "[FATAL] Cannot cd to ${PROJECT_ROOT}"
  exit 1
}

mkdir -p "${LOG_DIR}"

if [[ ! -f "HME_MSA/HME_main.py" ]]; then
  echo "[FATAL] HME_MSA/HME_main.py not found"
  exit 1
fi

if ! command -v python3 >/dev/null 2>&1; then
  echo "[FATAL] python3 is not available"
  exit 1
fi

echo "[INFO] Project root: ${PROJECT_ROOT}"
echo "[INFO] Training entry: ${PROJECT_ROOT}/HME_MSA/HME_main.py"
echo "[INFO] Logs: ${LOG_DIR}"
echo "[INFO] Python: $(command -v python3)"
python3 --version

if command -v nvidia-smi >/dev/null 2>&1; then
  echo "[INFO] GPU information:"
  nvidia-smi
else
  echo "[WARN] nvidia-smi is not available"
fi

unique_log_path() {
  local base_path="$1"
  if [[ ! -e "${base_path}" ]]; then
    echo "${base_path}"
    return
  fi
  local stem="${base_path%.log}"
  local stamp
  stamp="$(date +%Y%m%d_%H%M%S)"
  local candidate="${stem}_${stamp}.log"
  local i=1
  while [[ -e "${candidate}" ]]; do
    candidate="${stem}_${stamp}_${i}.log"
    i=$((i + 1))
  done
  echo "${candidate}"
}

run_one() {
  local cfg="$1"
  local d_l="$2"
  local latent_dim="$3"
  local mr="$4"
  local seed="$5"
  local log_path
  log_path="$(unique_log_path "${LOG_DIR}/mosi_ckpt_${cfg}_mr${mr}_seed${seed}.log")"

  local cmd=(
    python3 HME_main.py
    --dataset=mosi
    --learning_rate=4e-5
    --d_l="${d_l}"
    --missing_rate="${mr}"
    --layers=4
    --hyper_depth=3
    --latent_layers=4
    --latent_dim="${latent_dim}"
    --n_epochs=200
    --seed="${seed}"
  )

  if [[ "${DRY_RUN}" == "1" ]]; then
    printf '[DRY-RUN] cd %q && ' "${PROJECT_ROOT}/HME_MSA"
    printf '%q ' "${cmd[@]}"
    printf '2>&1 | tee %q\n' "${log_path}"
    return 0
  fi

  local start_epoch end_epoch elapsed
  start_epoch="$(date +%s)"
  echo "[RUN] cfg=${cfg} missing_rate=${mr} seed=${seed} start=$(date -Is) log=${log_path}"
  (
    cd "${PROJECT_ROOT}/HME_MSA" || exit 1
    printf '[COMMAND] '
    printf '%q ' "${cmd[@]}"
    printf '\n'
    "${cmd[@]}"
  ) 2>&1 | tee "${log_path}"
  local exit_code=${PIPESTATUS[0]}
  end_epoch="$(date +%s)"
  elapsed=$((end_epoch - start_epoch))
  if [[ "${exit_code}" -ne 0 ]]; then
    echo "[FAIL] cfg=${cfg} missing_rate=${mr} seed=${seed} exit_code=${exit_code} end=$(date -Is) elapsed_sec=${elapsed}" | tee -a "${log_path}"
  else
    echo "[OK] cfg=${cfg} missing_rate=${mr} seed=${seed} end=$(date -Is) elapsed_sec=${elapsed}" | tee -a "${log_path}"
  fi
  return 0
}

configs=("cfgD192:192:192")
if [[ "${INCLUDE_D96}" == "1" ]]; then
  configs+=("cfgD96:96:96")
fi
missing_rates=("0.0" "0.1" "0.2")
seeds=("111" "1111" "11111")

echo "[INFO] Experiment matrix:"
for cfg_spec in "${configs[@]}"; do
  IFS=: read -r cfg d_l latent_dim <<< "${cfg_spec}"
  for mr in "${missing_rates[@]}"; do
    for seed in "${seeds[@]}"; do
      echo "  ${cfg} mr=${mr} seed=${seed}"
    done
  done
done

for cfg_spec in "${configs[@]}"; do
  IFS=: read -r cfg d_l latent_dim <<< "${cfg_spec}"
  for mr in "${missing_rates[@]}"; do
    for seed in "${seeds[@]}"; do
      run_one "${cfg}" "${d_l}" "${latent_dim}" "${mr}" "${seed}"
    done
  done
done

if [[ "${DRY_RUN}" == "1" ]]; then
  echo "[INFO] Dry-run complete. No training was executed."
else
  echo "[INFO] All queued checkpoint-selection experiments finished."
fi
