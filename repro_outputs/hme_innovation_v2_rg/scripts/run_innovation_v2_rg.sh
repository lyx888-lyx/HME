#!/usr/bin/env bash
set -u

PROJECT_DIR="/root/rivermind-data/HME"
OUT_DIR="${PROJECT_DIR}/repro_outputs/hme_innovation_v2_rg"
LOG_DIR="${OUT_DIR}/logs"
CSV_DIR="${OUT_DIR}/csv"
EVAL_MASK_DIR="../repro_outputs/hme_innovation_v2_rg/eval_masks"

DRY_RUN=0
MODE="sanity"
SMOKE=0
N_EPOCHS=200
BEST_RG_METHOD="${BEST_RG_METHOD:-RG_reweight}"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --dry-run) DRY_RUN=1; shift ;;
    --sanity) MODE="sanity"; shift ;;
    --full) MODE="full"; shift ;;
    --smoke) SMOKE=1; MODE="smoke"; N_EPOCHS=2; shift ;;
    --n-epochs) N_EPOCHS="$2"; shift 2 ;;
    *) echo "Unknown argument: $1"; exit 2 ;;
  esac
done

cd "${PROJECT_DIR}" || exit 1
mkdir -p "${LOG_DIR}" "${CSV_DIR}" "${OUT_DIR}/eval_masks"

if [[ ! -f "HME_MSA/HME_main.py" ]]; then
  echo "ERROR: HME_MSA/HME_main.py not found"
  exit 1
fi
if ! command -v python3 >/dev/null 2>&1; then
  echo "ERROR: python3 not found"
  exit 1
fi

echo "Project: ${PROJECT_DIR}"
echo "Mode: ${MODE}"
echo "Epochs: ${N_EPOCHS}"
if command -v nvidia-smi >/dev/null 2>&1; then
  nvidia-smi
else
  echo "WARNING: nvidia-smi not available"
fi

unique_path() {
  local path="$1"
  if [[ -e "${path}" ]]; then
    local stem="${path%.*}"
    local ext="${path##*.}"
    echo "${stem}_$(date +%Y%m%d_%H%M%S).${ext}"
  else
    echo "${path}"
  fi
}

run_one() {
  local method="$1"
  local mr="$2"
  local seed="$3"
  local use_rg=0
  local rg_mode="token_reweight"
  local rg_scale="0.5"
  local rg_temp="1.0"

  case "${method}" in
    baseline) use_rg=0 ;;
    RG_reweight) use_rg=1; rg_mode="token_reweight"; rg_scale="0.5"; rg_temp="1.0" ;;
    RG_residual) use_rg=1; rg_mode="token_residual"; rg_scale="0.5"; rg_temp="1.0" ;;
    RG_reweight_soft) use_rg=1; rg_mode="token_reweight"; rg_scale="0.25"; rg_temp="1.5" ;;
    *) echo "Unknown method: ${method}"; return 2 ;;
  esac

  local log_path metrics_path
  log_path="$(unique_path "${LOG_DIR}/mosi_v2_${method}_mr${mr}_seed${seed}.log")"
  metrics_path="$(unique_path "${CSV_DIR}/epoch_metrics_${method}_mr${mr}_seed${seed}.csv")"

  local cmd=(
    python3 HME_main.py
    --dataset=mosi
    --learning_rate=4e-5
    --d_l=192
    --latent_dim=192
    --layers=4
    --hyper_depth=3
    --latent_layers=4
    --n_epochs="${N_EPOCHS}"
    --missing_rate="${mr}"
    --seed="${seed}"
    --fixed_eval_mask=1
    --eval_mask_seed=2026
    --eval_shuffle=0
    --export_epoch_metrics=1
    --epoch_metrics_path="${metrics_path}"
    --select_metric=valid_mae
    --eval_mask_dir="${EVAL_MASK_DIR}"
    --use_metric_mt=0
    --use_missing_prompt=0
    --use_reliability_gate="${use_rg}"
    --rg_mode="${rg_mode}"
    --rg_residual_scale="${rg_scale}"
    --rg_temperature="${rg_temp}"
    --rg_hidden_dim=128
    --rg_dropout=0.1
    --rg_use_missing_mask=1
    --rg_use_uncertainty=1
    --rg_use_token_stats=1
  )

  echo "============================================================"
  echo "START method=${method} mr=${mr} seed=${seed} time=$(date -Is)"
  echo "LOG ${log_path}"
  echo "EPOCH_METRICS ${metrics_path}"
  printf 'CMD cd HME_MSA &&'
  printf ' %q' "${cmd[@]}"
  printf '\n'

  if [[ "${DRY_RUN}" == "1" ]]; then
    return 0
  fi

  local start_ts end_ts rc
  start_ts=$(date +%s)
  (
    cd "${PROJECT_DIR}/HME_MSA" || exit 1
    "${cmd[@]}"
  ) 2>&1 | tee "${log_path}"
  rc=${PIPESTATUS[0]}
  end_ts=$(date +%s)
  echo "END method=${method} mr=${mr} seed=${seed} rc=${rc} elapsed_sec=$((end_ts - start_ts)) time=$(date -Is)"
  if [[ "${rc}" != "0" ]]; then
    echo "ERROR: run failed but continuing: method=${method} mr=${mr} seed=${seed}"
  fi
}

methods=(baseline RG_reweight RG_residual RG_reweight_soft)
mrs=(0.0 0.1 0.2)
seeds=(111)

if [[ "${MODE}" == "full" ]]; then
  methods=(baseline "${BEST_RG_METHOD}")
  seeds=(111 1111 11111)
fi
if [[ "${SMOKE}" == "1" ]]; then
  methods=(RG_reweight)
  mrs=(0.1)
  seeds=(111)
fi

for method in "${methods[@]}"; do
  for mr in "${mrs[@]}"; do
    for seed in "${seeds[@]}"; do
      run_one "${method}" "${mr}" "${seed}"
    done
  done
done

echo "All scheduled innovation v2 RG runs finished at $(date -Is)"
