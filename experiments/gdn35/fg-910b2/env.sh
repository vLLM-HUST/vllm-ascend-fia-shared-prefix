# Source from the isolated runtime directory
export FG="${FG:-/tmp/fjj-fg-1216}"
export HOME="$FG/home" ASCEND_PROCESS_LOG_PATH="$FG/home" OMP_NUM_THREADS=4
export PYTHONPATH="$FG/av:$FG/core:$FG/asc:$FG/extra:$FG/cpu:$FG/lib:$FG/deps:/usr/local/Ascend/cann-9.1.0/python/site-packages:/usr/local/Ascend/cann-9.1.0/opp/built-in/op_impl/ai_core/tbe"
export PYTHONDONTWRITEBYTECODE=1 VLLM_WORKER_MULTIPROC_METHOD=spawn
export VLLM_ENABLE_V1_MULTIPROCESSING=0 HF_HUB_OFFLINE=1
export SOC_VERSION=ascend910b1 MAX_JOBS=4
export VLLM_CACHE_ROOT="$FG/cache"
export PYTHONWARNINGS=ignore
export ASCEND_CUSTOM_OPP_PATH="$FG/asc/vllm_ascend/_cann_ops_custom/vendors/custom_transformer"
export LD_LIBRARY_PATH="$ASCEND_CUSTOM_OPP_PATH/op_api/lib:$FG/cpu/torch/lib:$FG/lib/torch_npu/lib:$LD_LIBRARY_PATH"
