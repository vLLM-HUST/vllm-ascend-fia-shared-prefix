#!/bin/bash
set -eu
: "${BACKEND:?}"
source flags.sh
echo "$BACKEND $DYNAMIC $LAYOUT $LOW $PREFIX $PARENT"
test ! -e vllm_ascend
export PYTHONUSERBASE="${PYTHONUSERBASE:-$HOME/.local}"
export HOME="$PWD/home" ASCEND_PROCESS_LOG_PATH="$PWD/home" TMPDIR=/tmp
export VLLM_WORKER_MULTIPROC_METHOD=spawn OMP_NUM_THREADS=4 VLLM_CACHE_ROOT="$PWD/cache"
export PYTHONPATH="$PWD:${PYTHONPATH:-}" VLLM_ENABLE_V1_MULTIPROCESSING=0
mkdir -p "$HOME"
if [ ! -d vllm_ascend ]; then
    cp -as /vllm-workspace/vllm-ascend/vllm_ascend .
    if [ "$DYNAMIC" = 1 ]; then sed -i 's/do_not_specialize=\["T", "B"\]/do_not_specialize=["T", "B", "task_num"]/;s/task_num: tl.constexpr,/task_num,/' vllm_ascend/ops/triton/fla/chunk_scaled_dot_kkt.py; fi
    sed -i '/^        if self.vllm_config.model_config.enable_return_routed_experts:/i\        __import__("watch").schedule(scheduler_output)
    /^                mamba_utils.do_mamba_copy_block(preprocess_bufs)/i\                __import__("watch").rows(self)\n                __import__("watch").copy(self,preprocess_bufs)
    /^                mamba_utils.do_mamba_copy_block(preprocess_bufs)/a\                __import__("watch").after_copy()' vllm_ascend/worker/model_runner_v1.py
    sed -i '/^        entry.aclgraph.replay()/i\        __import__("watch").replay(_EXTRA_CTX.is_draft_model,entry.batch_descriptor.num_tokens)' vllm_ascend/compilation/acl_graph.py
    sed -i 's/^            initial_state = ssm_state\[prefill_state_indices\].*/            initial_state = __import__("watch").initial(self.prefix,ssm_state,prefill_state_indices,prefill_has_initial_state,prefill_query_start_loc)/' vllm_ascend/ops/gdn.py
    sed -i '/^    def forward_fused_infer_attention(/,/^        num_tokens = attn_metadata.actual_seq_lengths_q/ { /^        num_tokens = attn_metadata.actual_seq_lengths_q\[-1\]/i\        block_table=__import__("watch").attention(attn_metadata,block_table,block_size)
    }' vllm_ascend/attention/attention_v1.py
    sed -i '/^            clear_ssm_states(initial_state, prefill_has_initial_state)/s/^            /            if initial_state.shape[-1] != 512: /' vllm_ascend/ops/gdn.py
    sed -i 's/torch.ops._C_ascend.chunk_gated_delta_rule_fwd_h(/__import__("watch").chunk(/' vllm_ascend/ops/triton/fla/chunk.py
    sed -i '/^            self.input_ids\[token_indices_to_sample\] = next_token_ids$/i\            next_token_ids = __import__("watch").boundary_token(self.runner,next_token_ids)' vllm_ascend/spec_decode/llm_base_proposer.py
    cp vllm_ascend/ops/gdn.py original_gdn.py
    if [ "$LAYOUT" = 1 ]; then python3 install_layout.py; fi
    if [ "$LOW" = 1 ]; then
    sed -i '/self._positions_np_buf = self._positions_cpu_buf.numpy()/a\        __import__("compact").positions = self.positions' vllm_ascend/worker/model_runner_v1.py
    sed -i '/core_attn_out_spec = torch.ops._C_ascend.npu_recurrent_gated_delta_rule(/a\                spec_index=spec_token_indx if mixed_qkv_non_spec is not None else None,' vllm_ascend/ops/gdn.py
    sed -i 's/torch.ops._C_ascend.npu_recurrent_gated_delta_rule(/__import__("watch").recurrent(/g' vllm_ascend/ops/gdn.py
    fi
    cp vllm_ascend/ops/gdn.py delta.py
fi
test ! -L vllm_ascend/ops/gdn.py
if [ "$BACKEND" = A ]; then cp original_gdn.py vllm_ascend/ops/gdn.py; else cp delta.py vllm_ascend/ops/gdn.py; fi
if [ "$PARENT" = 1 ]; then
vendor="$PWD/vllm_ascend/_cann_ops_custom/vendors/custom_transformer"
target="$vendor/op_impl/ai_core/tbe/kernel/ascend910b/chunk_gated_delta_rule_fwd_h"
[[ "$(realpath "$target")" == "$PWD/"* ]]
cp --remove-destination bin/Chunk*{.json,.o} "$target/"
export ASCEND_CUSTOM_OPP_PATH="$vendor"
export LD_LIBRARY_PATH="$vendor/op_api/lib:$LD_LIBRARY_PATH"
fi
sha256sum vllm_ascend/ops/gdn.py vllm_ascend/ops/triton/fla/chunk_scaled_dot_kkt.py
if [ "$1" = check ]; then exec python3 -u check.py; fi
test -f ../passed
python3 -u main.py "$@"
