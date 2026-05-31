#!/usr/bin/env bash

set -u

PROJECT_ROOT="/root/rivermind-data/HME"
OUTPUT_ROOT="${PROJECT_ROOT}/repro_outputs/hme_mosi_reproduce"
LOG_DIR="${OUTPUT_ROOT}/logs"
DRY_RUN=0

if [[ "${1:-}" == "--dry-run" || "${1:-}" == "-n" ]]; then
  DRY_RUN=1
fi

cd "${PROJECT_ROOT}" || {
  echo "[FATAL] Cannot cd to ${PROJECT_ROOT}"
  exit 1
}

mkdir -p "${LOG_DIR}"

if [[ -f "HME_main.py" ]]; then
  TRAIN_DIR="${PROJECT_ROOT}"
elif [[ -f "HME_MSA/HME_main.py" ]]; then
  TRAIN_DIR="${PROJECT_ROOT}/HME_MSA"
else
  echo "[FATAL] HME_main.py not found in ${PROJECT_ROOT} or ${PROJECT_ROOT}/HME_MSA"
  exit 1
fi

if ! command -v python3 >/dev/null 2>&1; then
  echo "[FATAL] python3 is not available"
  exit 1
fi

echo "[INFO] Project root: ${PROJECT_ROOT}"
echo "[INFO] Training directory: ${TRAIN_DIR}"
echo "[INFO] Logs: ${LOG_DIR}"
echo "[INFO] Python: $(command -v python3)"
python3 --version

if command -v nvidia-smi >/dev/null 2>&1; then
  echo "[INFO] GPU information:"
  nvidia-smi
else
  echo "[WARN] nvidia-smi is not available"
fi

if rg -n "add_argument\\([^\\n]*--seed|add_argument\\(['\\\"]--seed" "${TRAIN_DIR}/HME_main.py" >/dev/null 2>&1; then
  SUPPORTS_SEED=1
else
  SUPPORTS_SEED=0
fi
echo "[INFO] HME_main.py supports --seed: ${SUPPORTS_SEED}"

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
  local seed_or_run="$5"

  local suffix
  local seed_arg=()
  if [[ "${SUPPORTS_SEED}" == "1" ]]; then
    suffix="seed${seed_or_run}"
    seed_arg=(--seed="${seed_or_run}")
  else
    suffix="${seed_or_run}"
  fi

  local log_path
  log_path="$(unique_log_path "${LOG_DIR}/mosi_${cfg}_mr${mr}_${suffix}.log")"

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
  )

  if [[ "${SUPPORTS_SEED}" == "1" ]]; then
    cmd+=("${seed_arg[@]}")
  fi

  if [[ "${DRY_RUN}" == "1" ]]; then
    printf '[DRY-RUN] cd %q && ' "${TRAIN_DIR}"
    printf '%q ' "${cmd[@]}"
    printf '2>&1 | tee %q\n' "${log_path}"
    return 0
  fi

  echo "[RUN] cfg=${cfg} missing_rate=${mr} ${suffix} log=${log_path}"
  (
    cd "${TRAIN_DIR}" || exit 1
    printf '[COMMAND] '
    printf '%q ' "${cmd[@]}"
    printf '\n'
    "${cmd[@]}"
  ) 2>&1 | tee "${log_path}"
  local exit_code=${PIPESTATUS[0]}
  if [[ "${exit_code}" -ne 0 ]]; then
    echo "[FAIL] cfg=${cfg} missing_rate=${mr} ${suffix} exit_code=${exit_code}" | tee -a "${log_path}"
  else
    echo "[OK] cfg=${cfg} missing_rate=${mr} ${suffix}" | tee -a "${log_path}"
  fi
  return 0
}

configs=("cfgD96:96:96" "cfgD192:192:192")
missing_rates=("0.0" "0.1" "0.2")
seeds=("111" "1111" "11111")
runs=("run1" "run2" "run3")

echo "[INFO] Experiment matrix:"
for cfg_spec in "${configs[@]}"; do
  IFS=: read -r cfg d_l latent_dim <<< "${cfg_spec}"
  for mr in "${missing_rates[@]}"; do
    if [[ "${SUPPORTS_SEED}" == "1" ]]; then
      for seed in "${seeds[@]}"; do
        echo "  ${cfg} mr=${mr} seed=${seed}"
      done
    else
      for run_id in "${runs[@]}"; do
        echo "  ${cfg} mr=${mr} ${run_id}"
      done
    fi
  done
done

for cfg_spec in "${configs[@]}"; do
  IFS=: read -r cfg d_l latent_dim <<< "${cfg_spec}"
  for mr in "${missing_rates[@]}"; do
    if [[ "${SUPPORTS_SEED}" == "1" ]]; then
      for seed in "${seeds[@]}"; do
        run_one "${cfg}" "${d_l}" "${latent_dim}" "${mr}" "${seed}"
      done
    else
      for run_id in "${runs[@]}"; do
        run_one "${cfg}" "${d_l}" "${latent_dim}" "${mr}" "${run_id}"
      done
    fi
  done
done

if [[ "${DRY_RUN}" == "1" ]]; then
  echo "[INFO] Dry-run complete. No training was executed."
else
  echo "[INFO] All queued experiments finished. Check logs under ${LOG_DIR}."
fi
