import json
import sys
from pathlib import Path

from vllm import LLM


import os,time
print("INIT_START",time.time(),flush=True)

def main():
    assert sys.argv[1:] and "probe" not in sys.argv[1:]
    l = LLM(
        seed=0,
        model="/models/Qwen3.5-35B-A3B",
        tensor_parallel_size=2,
        dtype="bfloat16",
        max_model_len=65536,
        max_num_seqs=4,
        max_num_batched_tokens=10240,
        gpu_memory_utilization=0.85,
        num_gpu_blocks_override=740 if sys.argv[1]!='smoke' else None,
        language_model_only=True,
        enable_prefix_caching=True,
        mamba_cache_mode="align",
        speculative_config={"method": "mtp", "num_speculative_tokens": 1},
        worker_extension_cls="watch.Switch",
        enforce_eager=False,
        compilation_config={
            "cudagraph_mode": "FULL_DECODE_ONLY",
            "cudagraph_capture_sizes": [2, 4, 8],
        },
    )
    c = l.llm_engine.vllm_config
    print(
        "CONFIG",
        c.cache_config,
        c.scheduler_config,
        c.speculative_config,
        c.compilation_config.cudagraph_mode,
    )
    print("INIT_END",time.time(),flush=True)
    assert c.cache_config.block_size==2048 and c.cache_config.enable_prefix_caching
    if sys.argv[1]!="smoke": assert c.cache_config.num_gpu_blocks==740
    assert c.speculative_config.num_speculative_tokens==1
    import workload
    workload.run(l,l.get_tokenizer(),sys.argv[1:])

if __name__=="__main__":
    main()
