#!/bin/bash
set -eu
test "$(git -C /vllm-workspace/vllm rev-parse HEAD)" = 0fc695fc6d1d82e9a5ac6835ac8e4e1c83703665
test "$(git -C /vllm-workspace/vllm-ascend rev-parse HEAD)" = 5cb98caaadeff42b5b62b996e34bb2aaa29d20fd
export PYTHONUSERBASE="${PYTHONUSERBASE:-$HOME/.local}"
export HOME="$PWD/home" ASCEND_PROCESS_LOG_PATH="$PWD/home" TMPDIR=/tmp
export VLLM_WORKER_MULTIPROC_METHOD=spawn OMP_NUM_THREADS=4 VLLM_CACHE_ROOT="$PWD/cache"
export PYTHONPATH="$PWD:${PYTHONPATH:-}" VLLM_ENABLE_V1_MULTIPROCESSING=0
mkdir -p "$HOME"
if [ ! -d vllm_ascend ]; then
  cp -as /vllm-workspace/vllm-ascend/vllm_ascend .
  sed -i 's/torch.ops._C_ascend.npu_recurrent_gated_delta_rule(/__import__("joint").recurrent(/g' vllm_ascend/ops/gdn.py
  sed -i 's/do_not_specialize=\["T", "B"\]/do_not_specialize=["T", "B", "task_num"]/;s/task_num: tl.constexpr,/task_num,/' vllm_ascend/ops/triton/fla/chunk_scaled_dot_kkt.py
  sed -i '/^        if self.vllm_config.model_config.enable_return_routed_experts:/i\        __import__("joint").schedule(scheduler_output)
  /# Apply structured output bitmasks if present./i\        if __import__("joint").label and os.environ.get("BRANCH_TEST") == "1":\n            assert logits.shape[0] == 4\n            for lane in range(4):\n                logits[lane,32+lane] = 1e5
  /def _update_full_graph_params_if_needed(/,/if self.enable_enpu:/s/and not forward_context.capturing/and not forward_context.capturing and not __import__("joint").used/' vllm_ascend/worker/model_runner_v1.py
  sed -i 's/and os.environ.get("BRANCH_TEST")/and __import__("os").environ.get("BRANCH_TEST")/' vllm_ascend/worker/model_runner_v1.py
  sed -i '/entry.aclgraph = aclgraph/a\            __import__("joint").build(entry,self,args,kwargs)
  s/^        entry.aclgraph.replay()/        alt = __import__("joint").select(entry)\n        return __import__("hook").replay(entry,alt)/' vllm_ascend/compilation/acl_graph.py
  sed -i '/^    def full_graph_fia(/,/^        key, value, block_size, block_table, actual_seq_lengths_kv = / { /^        key, value, block_size, block_table, actual_seq_lengths_kv = /i\        if __import__("joint").capture:\n            return __import__("joint").attention(self,query,key,value,attn_metadata)
  }' vllm_ascend/attention/attention_v1.py
  sed -i '/^            ssm_state\[prefill_state_indices\] =/i\            if __import__("joint").label and last_recurrent_state.shape[0] == 4:\n                last_recurrent_state = last_recurrent_state[:1].expand_as(last_recurrent_state)' vllm_ascend/ops/gdn.py
  sed -i '/^            slots = attn_metadata.slot_mapping$/a\            if __import__("joint").label and key.shape[0] == 4096:\n                key = key[:1024].repeat(4, *([1] * (key.ndim - 1)))\n                value = value[:1024].repeat(4, *([1] * (value.ndim - 1)))' vllm_ascend/attention/attention_v1.py
  cp vllm_ascend/ops/gdn.py original_gdn.py
  python3 install_layout.py
  cp vllm_ascend/ops/gdn.py layout_gdn.py
fi
test ! -L vllm_ascend/ops/gdn.py
grep -q 'joint.*schedule(scheduler_output)' vllm_ascend/worker/model_runner_v1.py
grep -q 'joint.*attention(self' vllm_ascend/attention/attention_v1.py
grep -q 'joint.*build(entry' vllm_ascend/compilation/acl_graph.py
grep -q 'joint.*recurrent(' original_gdn.py
grep -q 'layout.*run(' layout_gdn.py
case "$ARM" in
  C|D|E) cp layout_gdn.py vllm_ascend/ops/gdn.py;;
  A|B) cp original_gdn.py vllm_ascend/ops/gdn.py;;
  *) exit 1;;
esac
export BRANCH_TEST=1
for rep in "$@"; do test ! -e "$ARM$rep.jsonl"; done
python3 -u bench.py "$@"
