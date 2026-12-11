@echo off
setlocal EnableExtensions EnableDelayedExpansion

rem Edit these defaults or set the same variables before launching this file.
if not defined CONDA_ENV set "CONDA_ENV="
if not defined PYTHON_EXE set "PYTHON_EXE=python"
if not defined DEVICE set "DEVICE=cuda"
if not defined DATASETS set "DATASETS=MBA MSL NAB SMAP SMD SWaT UCR synthetic"
if not defined MODELS set "MODELS=M0 M4"
if not defined SEED set "SEED=1"
if not defined WINDOW_SIZE set "WINDOW_SIZE=50"
if not defined EPOCHS set "EPOCHS=20"
if not defined BATCH_SIZE set "BATCH_SIZE=128"
if not defined LR set "LR="
if not defined WEIGHT_DECAY set "WEIGHT_DECAY=1e-5"
if not defined TRAIN_VAL_RATIO set "TRAIN_VAL_RATIO=0.8"
if not defined MIN_EPOCHS set "MIN_EPOCHS=5"
if not defined PATIENCE set "PATIENCE=4"
if not defined REL_DELTA set "REL_DELTA=0.005"
if not defined PA_K_LIST set "PA_K_LIST=20 50"
if not defined EVAL_ONLY set "EVAL_ONLY=0"
if not defined REUSE_CKPT set "REUSE_CKPT=1"
if not defined THRESHOLD_MODE set "THRESHOLD_MODE=val_calibrated"
if not defined K_SELECT_METRIC set "K_SELECT_METRIC=unadj_f1"
if not defined UNIVAR_QUANTILE set "UNIVAR_QUANTILE=99.0"
if not defined SWAT_PROCESSED_DIR set "SWAT_PROCESSED_DIR="
if not defined OUTPUT_DIR set "OUTPUT_DIR="

pushd "%~dp0"
if errorlevel 1 (
    echo Could not open the TranAD project directory. 1>&2
    exit /b 1
)

if defined CONDA_ENV (
    set "CONDA_BAT=conda.bat"
    if defined CONDA_EXE (
        for %%I in ("!CONDA_EXE!") do if exist "%%~dpI..\condabin\conda.bat" set "CONDA_BAT=%%~dpI..\condabin\conda.bat"
    )
    call "!CONDA_BAT!" activate "!CONDA_ENV!"
    if errorlevel 1 (
        echo Could not activate Conda environment "!CONDA_ENV!". Use an Anaconda Prompt or set PYTHON_EXE to a full path. 1>&2
        goto failed
    )
)

"!PYTHON_EXE!" -c "import sys" >nul 2>&1
if errorlevel 1 (
    echo Python was not found or could not start. Check PYTHON_EXE, CONDA_ENV, and PATH. 1>&2
    goto failed
)

set "CKPT_ARGS="
if "!REUSE_CKPT!"=="1" set "CKPT_ARGS=--reuse-ckpt"
if "!EVAL_ONLY!"=="1" set "CKPT_ARGS=!CKPT_ARGS! --eval-only"
set "OUT_ARG="
if defined OUTPUT_DIR set OUT_ARG=--output-dir "!OUTPUT_DIR!"
set "LR_ARG="
if defined LR set "LR_ARG=--lr !LR!"
set "SWAT_ARG="
if defined SWAT_PROCESSED_DIR set SWAT_ARG=--swat-processed-dir "!SWAT_PROCESSED_DIR!"

rem The Python entry point checks CUDA availability before loading data or training.
set "ERROR_LOG=%TEMP%\m0_m4_reviewer_!RANDOM!_!RANDOM!.log"
"!PYTHON_EXE!" -u experiments\run_m0_m4_reviewer_eval.py ^
    --datasets !DATASETS! --models !MODELS! --seed !SEED! ^
    --window-size !WINDOW_SIZE! --epochs !EPOCHS! --batch-size !BATCH_SIZE! ^
    --weight-decay !WEIGHT_DECAY! --train-val-ratio !TRAIN_VAL_RATIO! ^
    --min-epochs !MIN_EPOCHS! --patience !PATIENCE! --rel-delta !REL_DELTA! ^
    --pa-k-list !PA_K_LIST! --k-select-metric "!K_SELECT_METRIC!" ^
    !CKPT_ARGS! --threshold-mode "!THRESHOLD_MODE!" --univar-quantile "!UNIVAR_QUANTILE!" ^
    --device "!DEVICE!" !OUT_ARG! !LR_ARG! !SWAT_ARG! %* 2>"!ERROR_LOG!"
if errorlevel 1 (
    type "!ERROR_LOG!" 1>&2
    echo Python error log: "!ERROR_LOG!" 1>&2
    goto failed
)
type "!ERROR_LOG!" 1>&2
del /q "!ERROR_LOG!"
popd
exit /b 0

:failed
popd
exit /b 1
