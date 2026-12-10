"""Run a real offline worker once with the MOD disabled or killed."""

import json
from vllm import LLM, SamplingParams
from vllm_ascend_fia_decode_replay.plugin import policy_for

llm = LLM(
    model="/models/Qwen3-0.6B",
    dtype="bfloat16",
    compilation_config={
        "cudagraph_mode": "FULL_DECODE_ONLY",
        "cudagraph_capture_sizes": [1],
    },
    max_model_len=8192,
    max_num_seqs=1,
    kv_cache_memory_bytes=2 * 1024**3,
)
runner = llm.llm_engine.engine_core.engine_core.model_executor.driver_worker.worker.model_runner
if policy_for(runner) is not None:
    raise RuntimeError("Disabled MOD attached to a real worker")
(request,) = llm.generate(
    [{"prompt_token_ids": [1800 + i % 109 for i in range(3072)]}],
    SamplingParams(temperature=0, max_tokens=4, ignore_eos=True),
    use_tqdm=False,
)
print(
    json.dumps({"disabled_worker": True, "output": list(request.outputs[0].token_ids)})
)
