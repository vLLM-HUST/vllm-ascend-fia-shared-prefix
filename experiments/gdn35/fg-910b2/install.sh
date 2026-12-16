set -eu
source ./env.sh
python3 -m pip wheel --no-deps --no-build-isolation -w wheels .
python3 -m pip install --no-deps --upgrade --target "$FG/plugin" wheels/hust_fg_910b2-0.1.0*.whl
export PYTHONPATH="$FG/plugin:$FG/compat:$PYTHONPATH"
HUST_FG_ENABLE=1 python3 -c 'from vllm.plugins import load_general_plugins;load_general_plugins();from vllm.platforms import current_platform;print(current_platform);import vllm_ascend.worker.model_runner_v1;from hust_fg import runtime;print(runtime.__file__);assert runtime.installed'
