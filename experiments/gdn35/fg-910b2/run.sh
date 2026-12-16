set -eu
cd "${FG:-/tmp/fjj-fg-1216}"
source env.sh
export VLLM_USE_V2_MODEL_RUNNER="${VLLM_USE_V2_MODEL_RUNNER:-0}"
export PYTHONPATH="$FG/plugin:$FG/compat:$PYTHONPATH"
export HUST_FG_ENABLE=1 HUST_FG_FIA=0 HUST_FG_PARENT=0
export ARM="$1"
case "$ARM" in A|F|G|FG) ;; *) exit 2;; esac
if [[ $ARM == *F* ]]; then export HUST_FG_FIA=1; fi
if [[ $ARM == *G* ]]; then
    export PYTHONPATH="$FG/parent-fla:$PYTHONPATH" HUST_FG_PARENT=1 HUST_FG_ADMISSION="${HUST_FG_ADMISSION:-1}"
fi
export FLA_VENDOR="$FG/extra/fla_npu/opp/vendors/fla_npu_transformer"
if [[ $ARM == *G* ]]; then export FLA_VENDOR="$FG/parent-fla/fla_npu/opp/vendors/fla_npu_transformer"; fi
export ASCEND_CUSTOM_OPP_PATH="$FLA_VENDOR:$ASCEND_CUSTOM_OPP_PATH"
mkdir "$2"
cd "$2"
npu-smi info >before.txt
env | grep -E '^(HUST_FG_|ARM=|BATCH=|BLOCKS=|CYCLE=|PROFILE_SECONDS=|VLLM_USE_V2_MODEL_RUNNER=|VLLM_ENABLE_V1_MULTIPROCESSING=|PYTHONPATH=|ASCEND_CUSTOM_OPP_PATH=)' >flags.txt
python3 -u "$FG/bench/run.py" "$3" >engine.log 2>&1
npu-smi info >after.txt
