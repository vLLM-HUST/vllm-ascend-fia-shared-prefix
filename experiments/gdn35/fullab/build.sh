#!/bin/bash
set -eu
export HOME="$PWD/home" ASCEND_PROCESS_LOG_PATH="$PWD/home"
mkdir -p "$HOME" bin
root=/vllm-workspace/vllm-ascend/csrc
export ASCEND_CUSTOM_OPP_PATH=/vllm-workspace/vllm-ascend/vllm_ascend/_cann_ops_custom/vendors/custom_transformer
op=chunk_gated_delta_rule_fwd_h
cp -rT "$root/moe/$op/op_kernel" ./kernel_src
cp "$root/build/impl/dynamic/$op.py" .
python3 patch_kernel.py
bash "$root"/build/binary/ascend910b/gen/ChunkGatedDeltaRuleFwdH-*-2.sh --kernel-src="$PWD/kernel_src/$op.cpp" "$PWD/$op.py" "$PWD/bin"
test -f bin/ChunkGatedDeltaRuleFwdH_da7b8be16b2775c80bb697533cd61607.o
sha256sum bin/*.o
