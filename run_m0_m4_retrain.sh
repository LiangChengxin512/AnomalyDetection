#!/usr/bin/env bash
set -euo pipefail

# Edit these defaults or set the same variables in the calling environment.
CONDA_ENV="${CONDA_ENV:-}"
PYTHON_EXE="${PYTHON_EXE:-}"
DEVICE="${DEVICE:-auto}"
DATASETS="${DATASETS:-MBA MSL NAB SMAP SMD SWaT UCR synthetic}"
MODELS="${MODELS:-M0 M4}"
SEED="${SEED:-1}"
WINDOW_SIZE="${WINDOW_SIZE:-50}"
EPOCHS="${EPOCHS:-20}"
BATCH_SIZE="${BATCH_SIZE:-128}"
LR="${LR:-}"
WEIGHT_DECAY="${WEIGHT_DECAY:-1e-5}"
TRAIN_VAL_RATIO="${TRAIN_VAL_RATIO:-0.8}"
MIN_EPOCHS="${MIN_EPOCHS:-5}"
PATIENCE="${PATIENCE:-4}"
REL_DELTA="${REL_DELTA:-0.005}"
PA_K_LIST="${PA_K_LIST:-20 50}"
EVAL_ONLY="${EVAL_ONLY:-0}"
REUSE_CKPT="${REUSE_CKPT:-1}"
THRESHOLD_MODE="${THRESHOLD_MODE:-val_calibrated}"
K_SELECT_METRIC="${K_SELECT_METRIC:-unadj_f1}"
UNIVAR_QUANTILE="${UNIVAR_QUANTILE:-99.0}"
SWAT_PROCESSED_DIR="${SWAT_PROCESSED_DIR:-}"
OUTPUT_DIR="${OUTPUT_DIR:-}" # empty: discover the existing checkpoint directory

cd -- "$(dirname -- "${BASH_SOURCE[0]}")"

if [[ -n "$CONDA_ENV" ]]; then
    conda_exe="${CONDA_EXE:-conda}"
    if ! command -v "$conda_exe" >/dev/null 2>&1; then
        printf 'Conda was not found. Add conda to PATH or set CONDA_EXE.\n' >&2
        exit 1
    fi
    runner=("$conda_exe" run --no-capture-output -n "$CONDA_ENV" "${PYTHON_EXE:-python}")
else
    if [[ -z "$PYTHON_EXE" ]]; then
        if command -v python >/dev/null 2>&1; then
            PYTHON_EXE=python
        else
            PYTHON_EXE=python3
        fi
    fi
    if ! command -v "$PYTHON_EXE" >/dev/null 2>&1; then
        printf 'Python was not found. Set PYTHON_EXE or activate a Python environment.\n' >&2
        exit 1
    fi
    runner=("$PYTHON_EXE")
fi

read -r -a datasets <<< "$DATASETS"
read -r -a models <<< "$MODELS"
read -r -a pa_cutoffs <<< "$PA_K_LIST"
args=(
    --datasets "${datasets[@]}" --models "${models[@]}" --seed "$SEED"
    --window-size "$WINDOW_SIZE" --epochs "$EPOCHS" --batch-size "$BATCH_SIZE"
    --weight-decay "$WEIGHT_DECAY" --train-val-ratio "$TRAIN_VAL_RATIO"
    --min-epochs "$MIN_EPOCHS" --patience "$PATIENCE" --rel-delta "$REL_DELTA"
    --pa-k-list "${pa_cutoffs[@]}" --k-select-metric "$K_SELECT_METRIC"
    --threshold-mode "$THRESHOLD_MODE" --univar-quantile "$UNIVAR_QUANTILE"
    --device "$DEVICE"
)
[[ "$EVAL_ONLY" == 1 ]] && args+=(--eval-only)
[[ "$REUSE_CKPT" == 1 ]] && args+=(--reuse-ckpt)
if [[ -n "$OUTPUT_DIR" ]]; then
    args+=(--output-dir "$OUTPUT_DIR")
fi
if [[ -n "$LR" ]]; then
    args+=(--lr "$LR")
fi
if [[ -n "$SWAT_PROCESSED_DIR" ]]; then
    args+=(--swat-processed-dir "$SWAT_PROCESSED_DIR")
fi

exec "${runner[@]}" experiments/run_m0_m4_reviewer_eval.py "${args[@]}" "$@"
