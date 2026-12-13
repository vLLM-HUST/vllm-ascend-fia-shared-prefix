import sys

from vllm import LLM


def main():
    llm = LLM(
        model="/models/Qwen3.5-35B-A3B",
        tensor_parallel_size=2,
        dtype="bfloat16",
        max_model_len=9216,
        max_num_seqs=4,
        max_num_batched_tokens=4096,
        gpu_memory_utilization=0.85,
        language_model_only=True,
        enable_prefix_caching=False,
        speculative_config={"method": "mtp", "num_speculative_tokens": 1},
        worker_extension_cls="hook.Switch",
        enforce_eager=False,
        compilation_config={
            "cudagraph_mode": "FULL_DECODE_ONLY",
            "cudagraph_capture_sizes": [2, 4, 8],
        },
    )
    tok = llm.get_tokenizer()
    from workloads import run

    run(llm, tok, sys.argv[1:])


if __name__ == "__main__":
    main()
